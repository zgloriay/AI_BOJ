"""Streamlit controls and comparisons for the structural scenario engine."""
from contextlib import nullcontext
from dataclasses import replace
from datetime import date
from math import isfinite

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import get_reference
from historical_events import actual_policy, event_shocks, historical_baseline, historical_events, observed, period_baseline
from model import solve
from scenario_engine import (Baseline, CHANNELS, INSTRUMENTS, METRICS, Path,
                             annual_pct, quarter_add, simulate, solve_target)

PLOT_FIELDS = ("GDP index", "Price index", "Inflation (% q/q)", "Consumption (model units)",
               "Investment (model units)", "Labor (% of available time)", "Short rate (% annual)")


def quarter_of(value):
    return date(value.year, 1+3*((value.month-1)//3), 1)


def quarter_label(d):
    return f"{d.year} Q{(d.month-1)//3+1}"


def path_editor(key, first, seed=(), policy=False, include_announcement=True):
    labels = INSTRUMENTS if policy else CHANNELS
    selected = {v:k for k,v in labels.items()}
    fields = ["Channel / instrument","Magnitude","Starts","Quarters / half-life","Path","Custom values","Announcement"]
    content = [[labels[p.channel],p.size,p.start,p.duration,p.shape,
                ", ".join(map(str,p.custom)),p.announcement] for p in seed]
    df = pd.DataFrame(content,columns=fields).astype({"Magnitude":float,"Quarters / half-life":float})
    df["Starts"] = pd.to_datetime(df["Starts"])
    df["Announcement"] = pd.to_datetime(df["Announcement"])
    shapes = ["Temporary","Permanent"] if policy else ["Temporary","Permanent","Decaying","Custom"]
    config = {
        fields[0]:st.column_config.SelectboxColumn(options=list(labels.values()),required=True),
        fields[1]:st.column_config.NumberColumn(format="%.3f",default=0.,required=True),
        fields[2]:st.column_config.DateColumn(default=first,required=True),
        fields[3]:st.column_config.NumberColumn(min_value=1,max_value=40,step=1,default=1,required=True),
        fields[4]:st.column_config.SelectboxColumn(options=shapes,default="Temporary",required=True),
        fields[5]:st.column_config.TextColumn(help="Comma-separated quarterly levels in the selected channel's units."),
        fields[6]:st.column_config.DateColumn(help="Optional; only A₂ can enter before its implementation date."),
    }
    visible_fields=fields if include_announcement else fields[:-1]
    if not include_announcement:
        df=df.drop(columns=["Announcement"])
        config.pop("Announcement")
    result=st.data_editor(df,num_rows="dynamic",hide_index=True,column_config=config,
                          column_order=fields[:5] if policy else visible_fields,key=key)
    paths=[]
    for line,row in enumerate(result.to_dict("records"),1):
        label, mag, start, duration, shape, custom = [row[x] for x in fields[:6]]
        announcement = row.get("Announcement") if include_announcement else None
        if label not in selected or any(pd.isna(x) for x in (mag,start,duration,shape)):
            raise ValueError(f"Row {line}: choose the channel, magnitude, start date, duration and path.")
        if hasattr(start,"date"):
            start=start.date()
        ann = None if pd.isna(announcement) else announcement.date() if hasattr(announcement,"date") else announcement
        channel=selected[label]
        if ann and (channel!="a2" or ann>=start or shape=="Custom"):
            raise ValueError(f"Row {line}: use an earlier announcement only with a non-custom A₂ shock.")
        vals = ()
        if shape=="Custom":
            try:
                vals=tuple(float(x.strip()) for x in str(custom).split(","))
            except ValueError:
                raise ValueError(f"Row {line}: enter comma-separated numeric quarterly values.") from None
            if not vals or not all(isfinite(x) for x in vals):
                raise ValueError(f"Row {line}: enter finite custom values.")
        paths.append(Path(channel,float(mag),start,int(duration),shape,vals,ann))
    return tuple(paths)



def transmission_panel(key, first, seed=(), include_announcement=True):
    """Edit event-to-model assumptions using only the six course shock inputs."""
    with st.expander("Transmission Assumptions",expanded=True):
        st.caption(
            "Represent the event as changes in the model's exogenous variables. "
            "These are scenario assumptions, not estimated transmission coefficients."
        )
        st.markdown(
            "**A₁:** current productivity. **A₂:** expected future productivity.  \n"
            "**M:** money supply. **G:** government purchases.  \n"
            "**πᵉ:** expected inflation. **β:** preference for future consumption."
        )
        st.caption(
            "A₁, A₂, M and G use percent changes. πᵉ uses quarterly percentage-point changes. "
            "β uses percentage-point changes in its level, so +0.1 means adding 0.001. "
            "Set the start and duration for each change. All rows enter the model together."
        )
        return path_editor(key,first,seed,include_announcement=include_announcement)


def future_baseline_form(original, params, scenario_error):
    st.caption("Uses this solved Main Model scenario as the reference. You can also schedule later changes. "
               "Saved baselines stay in this browser session.")
    if message := st.session_state.pop("baseline_saved_message", None):
        st.success(message)
    paths = ()
    path_error = None
    if st.checkbox("Schedule additional baseline changes", key="save_with_path"):
        st.caption("For example, schedule A₂ at announcement and A₁ when adoption begins. "
                   "Keep those changes out of the later shock list unless you intend to add a second shock.")
        try:
            paths = path_editor("save_baseline_path",date(2026,7,1))
        except ValueError as exc:
            paths=()
            path_error=str(exc)
            st.info(path_error)
    name=st.text_input("Future baseline name",value="My Future Baseline",max_chars=80)
    if st.button("Set as Future Baseline",disabled=bool(scenario_error or path_error)):
        name=name.strip()
        if not name or name in (original.name, period_baseline("historical").name):
            st.error("Enter a different name for your future baseline.")
        else:
            candidate=Baseline(name,params,paths)
            if paths:
                first=min(quarter_of(p.announcement or p.start) for p in paths)
                last=max(quarter_add(quarter_of(p.start),max(1,len(p.custom) if p.shape=="Custom" else p.duration)-1)
                         for p in paths)
                total=4*(last.year-first.year)+(last.month-first.month)//3+1
                try:
                    simulate(candidate,first,total)
                except (ValueError,OverflowError) as exc:
                    st.error(f"Future baseline could not be saved: {exc}")
                    return
            st.session_state.setdefault("future_baselines",{})[name]=candidate
            st.session_state.baseline_saved_message = f"Saved {name}. Load it from the Main Model sidebar or select it in Possible Future Shocks."
            st.rerun()


@st.cache_data(show_spinner=False,max_entries=64)
def run(baseline,start,horizon,shocks=(),policy=()):
    return simulate(baseline,start,horizon,shocks,policy)


@st.cache_data(show_spinner=False,max_entries=32)
def target_run(*args):
    return solve_target(*args)


def policy_controls(key,start,horizon):
    st.subheader("Choose your policy response")
    mode=st.radio("Calculation mode",["No additional intervention","Forward simulation","Target-based solving"],
                  horizontal=True,key=key+"mode")
    st.caption("Set the money supply or the overnight rate for a given quarter. Government purchases can be changed with either option.")
    if mode=="No additional intervention":
        return (),None
    st.caption("Add one row per instrument. For target solving these are fixed policies; the selected lever below is the only policy the model adjusts.")
    policies=path_editor(key+"policies",start,policy=True)
    if mode=="Forward simulation":
        return policies,None
    instrument=st.selectbox("Instrument to solve for",list(INSTRUMENTS),format_func=INSTRUMENTS.get,key=key+"instrument")
    a,b,c=st.columns(3)
    start_at=a.number_input("Policy starts (quarter number)",0,horizon-1,0,key=key+"when")
    duration=b.number_input("Policy duration (quarters)",1,40,4,key=key+"duration")
    evaluation=c.number_input("Evaluate target in quarter",0,horizon-1,
                              min(start_at+duration-1,horizon-1),key=key+"eval")
    st.caption(f"Quarter 0 is {quarter_label(start)}. Policy runs from "
               f"{quarter_label(quarter_add(start,start_at))} through "
               f"{quarter_label(quarter_add(start,start_at+duration-1))}. "
               f"Target evaluated in {quarter_label(quarter_add(start,evaluation))}.")
    a,b,c=st.columns(3)
    default_low, default_high = {"overnight":(-100.,100.),"money":(-20.,20.),"fiscal":(-20.,20.)}[instrument]
    low=a.number_input("Minimum magnitude",value=default_low,key=key+instrument+"low")
    high=b.number_input("Maximum magnitude",value=default_high,key=key+instrument+"high")
    goal=c.selectbox("Objective",list(METRICS),format_func=METRICS.get,key=key+"goal")
    target=st.number_input("Target value (in objective units)",value=0.,format="%.3f",key=key+"goalvalue")
    st.caption("Output target 0 restores the selected baseline. Inflation is quarterly percent "
               "(0.5 means 0.5% in one quarter). Short rates are annual percent. "
               "Overnight policy changes are annual basis points; money and purchases use percent changes.")
    lever=Path(instrument,0.,quarter_add(start,start_at),duration)
    return policies,(lever,(low,high),goal,target,evaluation)


def slider_shock_paths(baseline, values, start, duration, shape):
    sizes = dict(values)
    # The sidebar sets β as a level. The quarterly engine takes a change in percentage points.
    sizes["beta"] = 100 * (sizes["beta"] - baseline.params.beta)
    return tuple(Path(channel, size, start, duration, shape)
                 for channel, size in sizes.items() if size != 0)


def main_policy_controls(start, horizon):
    mode = st.radio("Policy response", ["Shock only", "Forward simulation", "Solve for a target"],
                    horizontal=True, key="main_policy_mode")
    if mode == "Shock only":
        return (), None

    quarters = [quarter_add(start, t) for t in range(horizon)]
    first = st.selectbox("Policy starts", quarters, format_func=quarter_label, key="main_policy_start")
    duration = st.slider("Policy duration (quarters)", 1, 40, 4, key="main_policy_duration")
    bounds = {"overnight": (-100., 100.), "money": (-20., 20.), "fiscal": (-20., 20.)}
    if mode == "Forward simulation":
        monetary = st.radio("Monetary policy", ["No change", "overnight", "money"],
                            format_func=lambda x: INSTRUMENTS.get(x, x), horizontal=True, key="main_monetary")
        instruments = [] if monetary == "No change" else [monetary]
        if st.checkbox("Change government purchases", key="main_fiscal"):
            instruments.append("fiscal")
        policies = []
        for instrument in instruments:
            low, high = bounds[instrument]
            size = st.slider(INSTRUMENTS[instrument], low, high, 0., step=0.25, key="main_size_"+instrument)
            policies.append(Path(instrument, size, first, duration))
        return tuple(policies), None

    a, b = st.columns(2)
    goal = a.selectbox("Objective", list(METRICS), format_func=METRICS.get, key="main_goal")
    target = b.number_input(METRICS[goal], value=0., format="%.3f", key="main_target_"+goal)
    instrument = a.selectbox("Instrument to solve for", list(INSTRUMENTS),
                             format_func=INSTRUMENTS.get, key="main_instrument")
    evaluation = b.selectbox("Evaluate target in", quarters, index=quarters.index(first),
                             format_func=quarter_label, key="main_evaluation")
    low, high = bounds[instrument]
    with st.expander("Solver bounds and fixed policies"):
        a, b = st.columns(2)
        low = a.number_input("Minimum policy change", value=low, key="main_low_"+instrument)
        high = b.number_input("Maximum policy change", value=high, key="main_high_"+instrument)
        fixed = path_editor("main_fixed_policies", start, policy=True) if st.checkbox(
            "Include other fixed policy actions", key="main_has_fixed") else ()
    return fixed, (Path(instrument, 0., first, duration), (low, high), goal, target, quarters.index(evaluation))


def table_for(path, anchor, name):
    for r in path:
        yield {"Quarter":r.quarter,"Scenario":name,"GDP index":100*r.eq.y/anchor.y,
               "Price index":100*r.eq.p/anchor.p,"Inflation (% q/q)":r.inflation,
               "Short rate (% annual)":annual_pct(r.eq.i),
               "Consumption (model units)":r.eq.c1,"Investment (model units)":r.eq.k,
               "Labor (% of available time)":100*r.eq.labor,
               "Money supply (model units)":r.params.money,"Government purchases (model units)":r.params.g,
               "Overnight target (% annual)":r.overnight_target,
               "Maximum equation residual":r.residual}


def render_scenario(kind, page_title, fig_style, draw_is_lm, draw_pc, zoom, *, slider_baseline=None, slider_values=None):
    historical=kind=="history"
    main=kind=="main"
    key=kind+"_"
    if not main:
        title=("Historical Shocks" if historical else "Possible Future Shocks")
        subtitle=("Compare past BOJ decisions, a counterfactual, and observed Japanese data"
                  if historical else "Build a shock path and choose how policy responds")
        page_title(title,subtitle,"⌁")
    original=period_baseline()
    if historical:
        event=st.selectbox("Historical event",historical_events(),format_func=lambda e:e.name)
        baseline=historical_baseline(event)
        start,horizon=event.start,event.horizon
        st.caption(f"Period benchmark: {get_reference('historical').coverage}. "
                   f"Replay starts from its own pre-event baseline ({quarter_label(event.pre_event)}). "
                   "Uses revised historical data, including reconstructed expectations where applicable.")
        st.write(event.shock_note)
        st.caption("These are illustrative changes to class parameters. You can edit the values.")
        try:
            shocks=transmission_panel(key+event.name+"_no_announcement",start,event_shocks(event),include_announcement=False)
            if any(quarter_of(p.announcement or p.start)<start for p in shocks):
                raise ValueError("Start each shock on or after the first replay quarter.")
        except ValueError as exc:
            st.info(str(exc))
            return
        with st.expander("BOJ decision record and replay coverage",expanded=True):
            st.write(event.policy_note)
            for when,instrument,value,url in event.decisions:
                st.markdown(f"- {when} · {instrument}: {value} ([BOJ decision]({url}))")
    else:
        if main:
            st.subheader("Quarterly policy simulation")
            baseline = slider_baseline
            st.caption(f"Uses the sidebar sliders and {baseline.name}. "
                       "The diagrams above show the immediate shock. Compare policy responses by quarter below.")
        else:
            choices = {original.name: original, **st.session_state.get("future_baselines", {})}
            baseline = choices[st.selectbox("Future baseline", list(choices), key=key+"baseline")]
            st.caption(f"Default future reference: {get_reference('future').coverage}.")
        a,b=st.columns(2)
        default_start = date(2026,7,1)
        if main and baseline.name == period_baseline("historical").name:
            default_start = quarter_add(get_reference("historical").quarters[-1], 1)
        first=quarter_of(min((p.announcement or p.start for p in baseline.paths),default=default_start))
        start=quarter_of(a.date_input("Simulation start (uses the selected quarter)",value=first,
                                      key=key+baseline.name+"_start"))
        horizon=b.slider("Simulation horizon (quarters)" if main else "Forecast horizon (quarters)",
                         1,24,8,key=key+"horizon")
        if baseline.paths and start>first:
            st.info(f"Start by {quarter_label(first)} to include the first saved baseline change and its effects.")
            return
        if main:
            shape = st.radio("Shock path", ["Temporary", "Permanent", "Decaying"],
                             format_func=lambda x: "Persistent" if x == "Permanent" else x,
                             horizontal=True, key="main_shape")
            duration = 1
            if shape != "Permanent":
                label = "Half-life (quarters)" if shape == "Decaying" else "Shock duration (quarters)"
                duration = st.slider(label, 1, 40, 4 if shape == "Decaying" else 1, key="main_length_"+shape)
            shocks = slider_shock_paths(baseline, slider_values, start, duration, shape)
        else:
            presets=["AI adoption","Oil price increase",
                     "Lower consumer confidence","Global recession","Capacity loss","Custom / no preset"]
            preset=st.selectbox("Shock preset",presets,index=0 if baseline==original else len(presets)-1,
                                key=key+baseline.name+"_preset")
            seed={
                "AI adoption":(Path("a2",5,start,shape="Permanent"),Path("a1",3,quarter_add(start,2),shape="Permanent")),
                "Oil price increase":(Path("pi_e",.25,start,2,"Decaying"),),
                "Lower consumer confidence":(Path("beta",.2,start,2),),
                "Global recession":(Path("a2",-3,start,4,"Decaying"),),
                "Capacity loss":(Path("a1",-4,start,3,"Decaying"),),
            }.get(preset,())
            if baseline!=original and preset!="Custom / no preset":
                st.caption("The preset is added on top of the saved baseline path. Choose Custom / no preset to avoid repeating a saved shock.")
            st.caption("Each preset is an editable change to class parameters. For example, an oil-price increase is represented by higher expected inflation.")
            try:
                shocks=transmission_panel(key+preset+start.isoformat(),start,seed)
                if any(quarter_of(s.announcement or s.start)<start for s in shocks):
                    raise ValueError("Start the simulation by the earliest shock or announcement quarter.")
            except ValueError as exc:
                st.info(str(exc))
                return
    try:
        policies,target=main_policy_controls(start,horizon) if main else policy_controls(key,start,horizon)
        if any(quarter_of(p.start)<start or p.start>=quarter_add(start,horizon) for p in policies):
            raise ValueError("Start each chosen policy within the simulation horizon.")
        with st.spinner("Solving structural equilibria…"):
            reference=run(baseline,start,horizon)
            shock_only=run(baseline,start,horizon,shocks)
            paths={"Selected baseline":reference,"Shock only":shock_only}
            if historical:
                if rate_replay := actual_policy(event):
                    try:
                        paths["BOJ overnight rate replay"]=run(baseline,start,horizon,shocks,rate_replay)
                    except ValueError as exc:
                        st.info(f"BOJ overnight rate replay unavailable with these changes: {exc}")
                paths["Historical period benchmark"]=run(period_baseline("historical"),start,horizon)
            elif not main and baseline!=original:
                paths["Future period benchmark"]=run(original,start,horizon)
            user_path=shock_only
            user_error=None
            if target:
                lever,bounds,goal,target_value,evaluation=target
                try:
                    magnitude,user_path=target_run(baseline,start,horizon,shocks,policies,lever,bounds,
                                                  goal,target_value,evaluation,reference)
                    st.success(f"Required magnitude: {magnitude:.4g} · {INSTRUMENTS[lever.channel]}. "
                               f"Evaluation: {quarter_label(user_path[evaluation].quarter)}. "
                               "This is a feasible target match within your bounds.")
                    policies=(*policies,replace(lever,size=magnitude))
                    if goal == "inflation" and lever.value(user_path[evaluation].quarter) is None:
                        st.info("Policy has expired in the target quarter. It reaches this inflation target "
                                "through the previous quarter's price level. Its GDP effect in the target "
                                "quarter can therefore be zero.")
                except (ValueError,OverflowError) as exc:
                    user_error=str(exc)
            elif policies:
                try:
                    user_path=run(baseline,start,horizon,shocks,policies)
                except (ValueError,OverflowError) as exc:
                    user_error=str(exc)
            if user_error:
                st.warning("Alternative policy could not be simulated: "+user_error)
            else:
                paths["User-selected policy"]=user_path
    except (ValueError,OverflowError) as exc:
        st.error(str(exc))
        return

    anchor=solve(baseline.params)
    records=[row for name,path in paths.items() for row in table_for(path,anchor,name)]
    if historical:
        records.extend({**row,"Scenario":"Observed Japan"} for row in observed(event))
    data=pd.DataFrame(records)
    with st.expander("Compare quarterly paths") if main else nullcontext():
        field=st.selectbox("Chart variable",PLOT_FIELDS,key=key+"field")
        fig=go.Figure()
        for name,series in data.groupby("Scenario",sort=False):
            if series[field].notna().any():
                fig.add_trace(go.Scatter(x=series["Quarter"].map(quarter_label),y=series[field],name=name,
                                         mode="lines+markers",line={"dash":"dot" if name=="Observed Japan" else "solid"}))
        fig.update_yaxes(title_text=field)
        st.plotly_chart(fig_style(fig),use_container_width=True,key=key+"timeseries")
        st.caption("Price is an index; inflation is the change from the previous quarter. Rates are annual equivalents. "
                   "Investment is the current expenditure flow in model units."
                   + (" Observed data are validation series." if historical else ""))
        t=0
        if target and st.session_state.get(key+"target_evaluation") != (start,evaluation):
            st.session_state[key+"diagram_when"]=evaluation
            st.session_state[key+"target_evaluation"]=(start,evaluation)
        if horizon>1:
            t=st.select_slider("Equilibrium quarter",options=list(range(horizon)),value=0 if main else horizon-1,
                               format_func=lambda t:quarter_label(quarter_add(start,t)),key=key+"diagram_when")
        else:
            st.caption(f"Equilibrium quarter · {quarter_label(start)}")
        choice=st.selectbox("Compare against the selected baseline",list(paths)[1:],key=key+"diagram_series")
        st.caption(f"Diagrams compare {choice} with the selected baseline.")
        r0,r1=reference[t],paths[choice][t]
        r_shock=shock_only[t]
        a,b=st.columns(2)
        a.metric("Shock-only GDP vs baseline",f"{100*(r_shock.eq.y/r0.eq.y-1):+.2f}%")
        if user_error:
            b.metric("User policy GDP vs shock only","Unavailable",
                     help="The policy solve failed. Change the policy settings to calculate this comparison.")
        else:
            b.metric("User policy GDP vs shock only",f"{100*(user_path[t].eq.y/r_shock.eq.y-1):+.2f}%")
            if not policies:
                st.caption("Choose a policy response to calculate its additional effect on GDP.")
            elif all(p.value(r0.quarter) is None for p in policies):
                st.caption("No user policy is active in this displayed quarter. Choose a quarter within "
                           "the policy period to see its GDP effect.")
        st.caption(f"GDP comparisons shown for {quarter_label(r0.quarter)}.")
        a,b=st.columns(2)
        a.markdown("**IS–LM equilibrium**")
        b.markdown("**Price-setting schedule**")
        a.plotly_chart(draw_is_lm(r0.eq,r1.eq,r0.params,r1.params),use_container_width=True,config=zoom,key=key+"islm")
        b.plotly_chart(draw_pc(r0.eq,r1.eq,r0.params,r1.params),use_container_width=True,config=zoom,key=key+"prices")
        st.caption("At a policy rate target, the plotted LM curve uses the money supply that clears the market at that target.")
    with st.expander("Quarterly results, policy quantities and validation"):
        st.dataframe(data,hide_index=True,use_container_width=True)
        st.download_button("Download comparison CSV",data.to_csv(index=False),file_name=f"ai_boj_{kind}.csv",mime="text/csv")
        st.caption("If you set an overnight target, the broad-money value is the amount implied by market clearing.")
    if main:
        return
    with st.expander("Class equations"):
        st.latex(r"Y=C+K+G,\qquad r=i-\pi^e,\qquad Y=A_1L")
        st.latex(r"\frac{M}{P}=\frac{\lambda Y}{1+i}")
        st.caption("Each quarter is a separate equilibrium using the chosen parameter values. The sticky-price "
                   "reference stays fixed, so any persistence comes from how long you set the shock or policy to last.")
