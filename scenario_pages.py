"""Streamlit controls and comparisons for the structural scenario engine."""
from datetime import date
from math import isfinite

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import get_reference
from historical_events import EVENTS, actual_policy, event_shocks, historical_baseline, historical_events, no_change_policy, observed, period_baseline
from model import solve
from scenario_engine import (Baseline, CHANNELS, INSTRUMENTS, METRICS, Path, Transmission,
                             annual_pct, quarter_add, simulate, solve_target)

PLOT_FIELDS = ("GDP index", "Price index", "Inflation (% q/q)", "Consumption (model units)",
               "Investment (model units)", "Labor (% of available time)", "Short rate (% annual)",
               "Long rate (% annual)")


def quarter_of(value):
    return date(value.year, 1+3*((value.month-1)//3), 1)


def quarter_label(d):
    return f"{d.year} Q{(d.month-1)//3+1}"


def path_editor(key, first, seed=(), policy=False):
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
    result=st.data_editor(df,num_rows="dynamic",hide_index=True,column_config=config,
                          column_order=fields[:5] if policy else fields,key=key)
    paths=[]
    for line,row in enumerate(result.to_dict("records"),1):
        label, mag, start, duration, shape, custom, announcement = [row[x] for x in fields]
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


def future_baseline_form(original, params, scenario_error, long_annual):
    st.subheader("Save a future baseline")
    st.caption("Uses this solved Main Model scenario as the reference. You can also schedule later changes. "
               "Saved baselines stay in this browser session.")
    with st.expander("Optional baseline path"):
        st.caption("For example, schedule A₂ at announcement and A₁ when adoption begins. "
                   "Keep those changes out of the later shock list unless you intend to add a second shock.")
        path_error = None
        try:
            paths = path_editor("save_baseline_path",date(2026,7,1))
        except ValueError as exc:
            paths=()
            path_error=str(exc)
            st.info(path_error)
    name=st.text_input("Future baseline name",value="My Future Baseline",max_chars=80)
    if st.button("Set as Future Baseline",disabled=bool(scenario_error or path_error)):
        name=name.strip()
        if not name or name==original.name:
            st.error("Enter a different name for your future baseline.")
        else:
            candidate=Baseline(name,params,long_annual,paths)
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
            st.success(f"Saved {name}. Select it under Possible Future Shocks.")


@st.cache_data(show_spinner=False,max_entries=64)
def run(baseline,start,horizon,shocks=(),policy=(),assumptions=Transmission()):
    return simulate(baseline,start,horizon,shocks,policy,assumptions)


@st.cache_data(show_spinner=False,max_entries=32)
def target_run(*args):
    return solve_target(*args)


def assumptions_editor(prefix):
    defaults=Transmission()
    controls = (
        ("price_carry","Lagged price pass-through",0.,1.),
        ("runoff","JGB holdings runoff per quarter",0.,1.),
        ("broad_money_per_tn","Broad money response (% per ¥tn of reserves)",0.,1.),
        ("qe_base_per_tn","Reserve creation (¥tn per ¥tn of retained JGBs)",0.,2.),
        ("qe_term_bp_per_tn","Term premium response (annual bp per ¥tn of retained JGBs)",0.,5.),
        ("short_to_long","Overnight-to-long yield pass-through",0.,2.),
        ("loan_pass","Financing spread pass-through to private decisions",0.,1.),
    )
    with st.expander("Transmission assumptions and sensitivity"):
        st.caption("These coefficients are illustrative. Adjust them to see how sensitive the paths are. "
                   "They do not override the Japan baseline calibration.")
        result={k:st.number_input(label,min_value=lo,max_value=hi,value=getattr(defaults,k),
                                  step=.01,key=prefix+k) for k,label,lo,hi in controls}
    return Transmission(**result)


def policy_controls(key,start,horizon):
    st.subheader("Choose your policy response")
    mode=st.radio("Calculation mode",["No additional intervention","Forward simulation","Target-based solving"],
                  horizontal=True,key=key+"mode")
    st.caption("Fiscal spending is a government instrument. An overnight target makes broad money endogenous. "
               "Use either a YCC ceiling or a JGB purchase flow in the same quarter.")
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
    evaluation=c.number_input("Evaluate target in quarter",0,horizon-1,horizon-1,key=key+"eval")
    a,b,c=st.columns(3)
    default_low, default_high = {"overnight":(-100.,100.),"omo":(-10.,30.),"qe":(0.,30.),
                                  "ycc":(0.,3.),"fiscal":(-20.,20.)}[instrument]
    low=a.number_input("Minimum magnitude",value=default_low,key=key+instrument+"low")
    high=b.number_input("Maximum magnitude",value=default_high,key=key+instrument+"high")
    goal=c.selectbox("Objective",list(METRICS),format_func=METRICS.get,key=key+"goal")
    target=st.number_input("Target value (in objective units)",value=0.,format="%.3f",key=key+"goalvalue")
    lever=Path(instrument,0.,quarter_add(start,start_at),duration)
    return policies,(lever,(low,high),goal,target,evaluation)


def table_for(path, anchor, name):
    for r in path:
        yield {"Quarter":r.quarter,"Scenario":name,"GDP index":100*r.eq.y/anchor.y,
               "Price index":100*r.eq.p/anchor.p,"Inflation (% q/q)":r.inflation,
               "Short rate (% annual)":annual_pct(r.eq.i),"Long rate (% annual)":r.long_annual,
               "Consumption (model units)":r.eq.c1,"Investment (model units)":r.eq.k,
               "Labor (% of available time)":100*r.eq.labor,
               "Broad money (model units)":r.params.money,"Modeled reserve change (¥tn)":r.base_change,
               "JGB holdings above reference (¥tn)":r.holdings,"Net JGB additions (¥tn)":r.qe_flow,
               "OMO outstanding (¥tn)":r.omo,"Overnight target (% annual)":r.overnight_target,
               "YCC ceiling (% annual)":r.ycc_ceiling,"Fiscal change (%)":r.fiscal_pct,
               "Maximum equation residual":r.residual}


def render_scenario(kind, page_title, fig_style, draw_is_lm, draw_pc, zoom):
    historical=kind=="history"
    key=kind+"_"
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
        oil_pass=.15
        if event==EVENTS[1]:
            oil_pass=st.number_input("Oil-price pass-through to marginal costs",0.,1.,.15,.01)
        shocks=event_shocks(event,oil_pass)
        with st.expander("BOJ decision record and replay coverage",expanded=True):
            st.write(event.policy_note)
            for when,instrument,value,url in event.decisions:
                st.markdown(f"- {when} · {instrument}: {value} ([BOJ decision]({url}))")
    else:
        choices={original.name:original,**st.session_state.get("future_baselines",{})}
        baseline=choices[st.selectbox("Future baseline",list(choices),key=key+"baseline")]
        st.caption(f"Default future reference: {get_reference('future').coverage}.")
        a,b=st.columns(2)
        first=quarter_of(min((p.announcement or p.start for p in baseline.paths),default=date(2026,7,1)))
        start=quarter_of(a.date_input("Simulation start (uses the selected quarter)",value=first,
                                      key=key+baseline.name+"_start"))
        horizon=b.slider("Forecast horizon (quarters)",1,24,8,key=key+"horizon")
        if baseline.paths and start>first:
            st.info(f"Start by {quarter_label(first)} to include the first saved baseline change and its effects.")
            return
        presets=["AI adoption","Oil price increase","Higher foreign financing rates",
                 "Lower consumer confidence","Global recession","Capacity loss","Custom / no preset"]
        preset=st.selectbox("Shock preset",presets,index=0 if baseline==original else len(presets)-1,
                            key=key+baseline.name+"_preset")
        seed={
            "AI adoption":(Path("a2",5,start,shape="Permanent"),Path("a1",3,quarter_add(start,2),shape="Permanent")),
            "Oil price increase":(Path("cost_wedge",5,start,2,"Decaying"),),
            "Higher foreign financing rates":(Path("financing",100,start,3,"Decaying"),),
            "Lower consumer confidence":(Path("beta",.2,start,2),),
            "Global recession":(Path("nx",-3,start,4,"Decaying"),),
            "Capacity loss":(Path("a1",-4,start,3,"Decaying"),),
        }.get(preset,())
        if baseline!=original and preset!="Custom / no preset":
            st.caption("The preset is added on top of the saved baseline path. Choose Custom / no preset to avoid repeating a saved shock.")
        st.caption("Presets are editable channel assumptions. Financing shocks do not model exchange rates; "
                   "capacity loss does not model destroyed capital stocks. Announcements enter through A₂ only.")
        try:
            shocks=path_editor(key+preset+start.isoformat(),start,seed)
            if any(quarter_of(s.announcement or s.start)<start for s in shocks):
                raise ValueError("Start the simulation by the earliest shock or announcement quarter.")
        except ValueError as exc:
            st.info(str(exc))
            return
    assumptions=assumptions_editor(key)
    try:
        policies,target=policy_controls(key,start,horizon)
        if any(quarter_of(p.start)<start or p.start>=quarter_add(start,horizon) for p in policies):
            raise ValueError("Start each chosen policy within the simulation horizon.")
        with st.spinner("Solving structural equilibria…"):
            reference=run(baseline,start,horizon,assumptions=assumptions)
            shock_only=run(baseline,start,horizon,shocks,no_change_policy(event) if historical else (),assumptions)
            paths={"Selected baseline":reference,"Shock only":shock_only}
            if historical:
                paths["Documented BOJ policy replay"]=run(baseline,start,horizon,shocks,actual_policy(event),assumptions)
                paths["Historical period benchmark"]=run(period_baseline("historical"),start,horizon,assumptions=assumptions)
            elif baseline!=original:
                paths["Future period benchmark"]=run(original,start,horizon,assumptions=assumptions)
            user_path=shock_only
            user_error=None
            if target:
                lever,bounds,goal,target_value,evaluation=target
                try:
                    magnitude,user_path=target_run(baseline,start,horizon,shocks,policies,lever,bounds,
                                                  goal,target_value,evaluation,reference,assumptions)
                    st.success(f"Required magnitude: {magnitude:.4g} · {INSTRUMENTS[lever.channel]}. "
                               f"Evaluation: {quarter_label(user_path[evaluation].quarter)}. "
                               "This is a feasible target match within your bounds.")
                except (ValueError,OverflowError) as exc:
                    user_error=str(exc)
            elif policies:
                try:
                    user_path=run(baseline,start,horizon,shocks,policies,assumptions)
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
    field=st.selectbox("Chart variable",PLOT_FIELDS,key=key+"field")
    fig=go.Figure()
    for name,series in data.groupby("Scenario",sort=False):
        if series[field].notna().any():
            fig.add_trace(go.Scatter(x=series["Quarter"].map(quarter_label),y=series[field],name=name,
                                     mode="lines+markers",line={"dash":"dot" if name=="Observed Japan" else "solid"}))
    fig.update_yaxes(title_text=field)
    st.plotly_chart(fig_style(fig),use_container_width=True,key=key+"timeseries")
    st.caption("Price is an index; inflation is the change from the previous quarter. Rates are annual equivalents. "
               "Investment is the current expenditure flow in model units. Observed data are validation series.")
    t=st.select_slider("Equilibrium quarter",options=list(range(horizon)),value=horizon-1,
                       format_func=lambda t:quarter_label(quarter_add(start,t)),key=key+"diagram_when")
    choice=st.selectbox("Compare against the selected baseline",list(paths)[1:],key=key+"diagram_series")
    r0,r1=reference[t],paths[choice][t]
    r_shock=shock_only[t]
    if not user_error:
        a,b=st.columns(2)
        a.metric("Shock-only GDP vs baseline",f"{100*(r_shock.eq.y/r0.eq.y-1):+.2f}%")
        b.metric("User policy GDP vs shock only",f"{100*(user_path[t].eq.y/r_shock.eq.y-1):+.2f}%")
    a,b=st.columns(2)
    a.markdown("**IS–LM equilibrium**")
    b.markdown("**Price-setting schedule**")
    a.plotly_chart(draw_is_lm(r0.eq,r1.eq,r0.params,r1.params),use_container_width=True,config=zoom,key=key+"islm")
    b.plotly_chart(draw_pc(r0.eq,r1.eq,r0.params,r1.params),use_container_width=True,config=zoom,key=key+"prices")
    st.caption("At a policy rate target, the plotted LM curve uses the money supply that clears the market at that target.")
    with st.expander("Quarterly results, policy quantities and validation"):
        st.dataframe(data,hide_index=True,use_container_width=True)
        st.download_button("Download comparison CSV",data.to_csv(index=False),file_name=f"ai_boj_{kind}.csv",mime="text/csv")
        st.caption("A blank reserve change under a rate peg means net accommodation is not identified. "
                   "The broad-money value is the amount implied by market clearing.")
    with st.expander("Model equations and path assumptions"):
        st.latex(r"Y=C+K+G+NX,\qquad r_{fin}=i-\pi^e+\text{financing wedge},\qquad Y=A_1L")
        st.latex(r"P^s_t=P^s_{ref}(P_{t-1}/P_{ref})^{\rho},\qquad H_t=(1-\delta)H_{t-1}+\Delta H_t")
        st.caption("The economy solves a new two-period equilibrium each quarter; only partial price carryover "
                   "and additional JGB holdings link quarters internally. Investment does not accumulate as a state. "
                   "Temporary and permanent describe the input paths, not guaranteed output dynamics. "
                   "Dated changes are prorated by days active in a quarter; a YCC ceiling is applied as a quarterly level. "
                   "The target solver searches the chosen bounds for a feasible crossing with the selected lever.")
