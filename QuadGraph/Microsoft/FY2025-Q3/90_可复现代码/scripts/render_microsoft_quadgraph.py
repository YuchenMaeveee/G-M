#!/usr/bin/env python3
"""Render two presentation-ready, data-backed Microsoft QuadGraph views."""
from __future__ import annotations
import csv,json,textwrap
from collections import Counter,defaultdict
from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS={"COMMUNITY":"#7651B5","DOCUMENT":"#2479B8","KNOWLEDGE":"#BC6C18","ATTRIBUTE":"#168065"}
FILLS={"COMMUNITY":"#F1EBFA","DOCUMENT":"#E8F3FB","KNOWLEDGE":"#FFF3E2","ATTRIBUTE":"#E8F6F1"}

def read_csv(p:Path):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def compact(s,n=36):
    s=" ".join(str(s or "").split());return s if len(s)<=n else s[:n-1]+"…"
def label_for(node:dict[str,str]):
    return compact(node.get("label") or node.get("node_id"),44)
def box(ax,x,y,w,h,text,layer,dashed=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.012,rounding_size=0.014",fc="white",ec=COLORS[layer],lw=1.8,linestyle="--" if dashed else "-",zorder=3))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=8.3,color="#173247",wrap=True,zorder=4)
def arrow(ax,p1,p2,txt,color="#58768B",rad=0.0):
    a=FancyArrowPatch(p1,p2,arrowstyle="-|>",mutation_scale=10,lw=1.15,color=color,connectionstyle=f"arc3,rad={rad}",zorder=2)
    ax.add_patch(a);mx=(p1[0]+p2[0])/2;my=(p1[1]+p2[1])/2;ax.text(mx,my+0.012,txt,fontsize=6.7,color=color,ha="center",va="bottom",bbox=dict(fc="white",ec="none",alpha=.82,pad=.5),zorder=5)

def data(root:Path):
    s4=root/"07_社区层与四层整合";s3=root/"06_属性层"
    nodes={r["node_id"]:r for r in read_csv(s4/"unified_node_registry.csv")};edges=read_csv(s4/"unified_edge_registry.csv")
    attrs=read_csv(s3/"attribute_nodes.csv");assign=read_csv(s4/"document_community_assignments.csv");comms={r["community_id"]:r for r in read_csv(s4/"community_nodes.csv")}
    return nodes,edges,attrs,assign,comms

def select_event(root:Path,event_type:str,preferred_docs:set[str]):
    events=read_csv(root/"05_知识图谱层"/"event_nodes.csv")
    matches=[e for e in events if e["event_type"]==event_type]
    matches.sort(key=lambda e:(
        -len(preferred_docs & set(json.loads(e["supporting_document_ids_json"]))),
        e["status"]=="CANDIDATE_REVIEW",
        -int(e["source_count"]),
        e["event_id"],
    ))
    if not matches:raise RuntimeError(f"No event found for {event_type}")
    return matches[0]["event_id"]

def render_financial_subgraph(root:Path,out:Path):
    nodes,edges,attrs,assign,comms=data(root);by_metric={(a["metric_id"],a["period_key"]):a for a in attrs}
    docs=["DOC:MSFT:FY2025Q3:10Q","DOC:MSFT:FY2025Q3:ECC"]
    cid=next(a["community_id"] for a in assign if a["document_id"]==docs[0])
    financial_event=select_event(root,"FINANCIAL_RESULTS",set(docs));guidance_event=select_event(root,"GUIDANCE_OUTLOOK",{docs[1]})
    ids=[cid,*docs,financial_event,guidance_event,"COMPANY:MSFT","PRODUCT:AZURE","SEGMENT:MICROSOFT_CLOUD"]
    wanted=[("METRIC:TOTAL_REVENUE","FY2025_Q3"),("METRIC:DILUTED_EPS","FY2025_Q3"),("METRIC:CAPEX_CASH_PAYMENTS","FY2025_Q3"),("METRIC:MICROSOFT_CLOUD_REVENUE","FY2025_Q3"),("METRIC:AZURE_REVENUE_GROWTH_GUIDANCE","FY2025_Q4_GUIDANCE")]
    aids=[by_metric[k]["attribute_id"] for k in wanted];ids+=aids;selected=set(ids)
    a1,a2,a3,a4,a5=aids
    display_edges={
        (cid,docs[0],"CONTAINS_DOCUMENT"),(cid,docs[1],"CONTAINS_DOCUMENT"),
        (docs[0],financial_event,"EVIDENCES"),
        (docs[1],financial_event,"EVIDENCES"),
        (docs[1],guidance_event,"EVIDENCES"),
        (financial_event,"COMPANY:MSFT","INVOLVES_COMPANY"),
        (financial_event,"PRODUCT:AZURE","AFFECTS_PRODUCT"),
        (financial_event,"SEGMENT:MICROSOFT_CLOUD","AFFECTS_SEGMENT"),
        (guidance_event,"COMPANY:MSFT","INVOLVES_COMPANY"),
        (docs[0],a1,"EVIDENCES_ATTRIBUTE"),(docs[0],a2,"EVIDENCES_ATTRIBUTE"),(docs[0],a3,"EVIDENCES_ATTRIBUTE"),
        (docs[1],a4,"EVIDENCES_ATTRIBUTE"),(docs[1],a5,"EVIDENCES_ATTRIBUTE"),
        ("COMPANY:MSFT",a1,"HAS_ATTRIBUTE"),("COMPANY:MSFT",a2,"HAS_ATTRIBUTE"),("COMPANY:MSFT",a3,"HAS_ATTRIBUTE"),
        ("SEGMENT:MICROSOFT_CLOUD",a4,"HAS_ATTRIBUTE"),("PRODUCT:AZURE",a5,"HAS_ATTRIBUTE"),
    }
    actual=[e for e in edges if (e["source_id"],e["target_id"],e["relation_type"]) in display_edges]
    pos={cid:(.08,.82),docs[0]:(.30,.76),docs[1]:(.30,.52),financial_event:(.52,.76),guidance_event:(.52,.50),"COMPANY:MSFT":(.52,.26),"PRODUCT:AZURE":(.69,.57),"SEGMENT:MICROSOFT_CLOUD":(.69,.34)}
    for i,a in enumerate(aids):pos[a]=(.84,.84-i*.165)
    fig,ax=plt.subplots(figsize=(17,10),dpi=190);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off");fig.patch.set_facecolor("white")
    bands=[("COMMUNITY",.02,.18),("DOCUMENT",.20,.41),("KNOWLEDGE",.43,.76),("ATTRIBUTE",.78,.98)]
    for layer,x0,x1 in bands:
        ax.add_patch(FancyBboxPatch((x0,.10),x1-x0,.78,boxstyle="round,pad=.008,rounding_size=.012",fc=FILLS[layer],ec="none",zorder=0));ax.text(x0+.012,.90,layer.title()+" Layer",fontsize=14,weight="bold",color=COLORS[layer])
    labels={cid:"C1\nFinancial Results & Guidance",docs[0]:"D1  SEC Form 10-Q\nFY2025 Q3 · filed 2025-04-30",docs[1]:"D2  Earnings Call\nFY2025 Q3 · 2025-04-30",financial_event:"E1  Financial results\nRevenue, EPS and segment results",guidance_event:"E2  FY2025 Q4 guidance\nAzure, segment and cost outlook","COMPANY:MSFT":"K1  Microsoft Corporation","PRODUCT:AZURE":"K2  Microsoft Azure","SEGMENT:MICROSOFT_CLOUD":"K3  Microsoft Cloud"}
    for i,(m,p) in enumerate(wanted):
        a=by_metric[(m,p)];val=(a["value_low"]+"–"+a["value_high"] if a["value_low"] else a["value_numeric"] or a["value_text"]);labels[a["attribute_id"]]=f"A{i+1}  {a['metric_name']}\n{val} {a['unit']}"
    dims={"COMMUNITY":(.12,.13),"DOCUMENT":(.17,.12),"KNOWLEDGE":(.17,.105),"ATTRIBUTE":(.13,.105)}
    for nid,(x,y) in pos.items():
        layer=nodes[nid]["layer"];w,h=dims[layer];box(ax,x-w/2,y-h/2,w,h,labels.get(nid,label_for(nodes[nid])),layer,nodes[nid].get("status")=="CANDIDATE_REVIEW")
    centers=pos
    for e in actual:
        s,t=e["source_id"],e["target_id"];p1,p2=centers[s],centers[t];sw,sh=dims[nodes[s]["layer"]];tw,th=dims[nodes[t]["layer"]]
        if p2[0]>p1[0]+.01: start=(p1[0]+sw/2,p1[1]);end=(p2[0]-tw/2,p2[1])
        elif p2[1]<p1[1]: start=(p1[0],p1[1]-sh/2);end=(p2[0],p2[1]+th/2)
        else: start=(p1[0],p1[1]+sh/2);end=(p2[0],p2[1]-th/2)
        arrow(ax,start,end,e["relation_type"].replace("_"," ").title(),COLORS.get(nodes[s]["layer"],"#58768B"),.035 if abs(p1[1]-p2[1])<.03 else 0)
    ax.text(.03,.975,"Microsoft FY2025 Q3: Real Four-Layer Financial Subgraph",fontsize=24,weight="bold",color="#102D4F",va="top")
    ax.text(.03,.94,"All displayed nodes and labeled edges are selected from the verified unified graph; extraction chunks are not nodes.",fontsize=10.5,color="#5B7282",va="top")
    ax.text(.03,.045,f"{len(selected)} real nodes · {len(actual)} displayed real relationships · graph cutoff 2025-04-30",fontsize=9,color="#5B7282")
    out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,bbox_inches="tight",facecolor="white");plt.close(fig)

def render_real_multidocument_quadgraph(root:Path,out:Path):
    nodes,edges,attrs,assign,comms=data(root);official={"DOC:MSFT:FY2025Q3:10Q","DOC:MSFT:FY2025Q3:ECC"}
    evid_by_doc=Counter(e["source_id"] for e in edges if e["relation_type"]=="EVIDENCES" and nodes.get(e["source_id"],{}).get("layer")=="DOCUMENT")
    news=[d for d,_ in evid_by_doc.most_common() if d not in official and nodes.get(d,{}).get("node_type")=="NewsDocument"][:3];docs=["DOC:MSFT:FY2025Q3:10Q","DOC:MSFT:FY2025Q3:ECC"]+news
    assign_map={a["document_id"]:a["community_id"] for a in assign};cids={assign_map[d] for d in docs};selected=set(cids)|set(docs)
    preferred={"DOC:MSFT:FY2025Q3:10Q":select_event(root,"FINANCIAL_RESULTS",official),"DOC:MSFT:FY2025Q3:ECC":select_event(root,"GUIDANCE_OUTLOOK",official)}
    doc_event=[]
    for d in docs:
        candidates=sorted(e["target_id"] for e in edges if e["source_id"]==d and e["relation_type"]=="EVIDENCES")
        if candidates:doc_event.append((d,preferred.get(d,candidates[0])))
    event_ids=[e for _,e in doc_event];selected.update(event_ids)
    event_entity=[]
    for eid in event_ids:
        candidates=[e for e in edges if e["source_id"]==eid and e["relation_type"] in {"INVOLVES_COMPANY","AFFECTS_PRODUCT","AFFECTS_SEGMENT","OCCURRED_IN_MARKET","INVOLVES_ORGANIZATION","INVOLVES_POLICY_OR_TECHNOLOGY"}]
        candidates.sort(key=lambda e:(e["target_id"]=="COMPANY:MSFT",e["relation_type"],e["target_id"]))
        if candidates:event_entity.append((eid,candidates[0]["target_id"],candidates[0]["relation_type"]))
    selected.update(t for _,t,_ in event_entity)
    chosen=[]
    for metric,period in [("METRIC:TOTAL_REVENUE","FY2025_Q3"),("METRIC:MICROSOFT_CLOUD_REVENUE","FY2025_Q3"),("METRIC:AZURE_REVENUE_GROWTH_GUIDANCE","FY2025_Q4_GUIDANCE")]:
        chosen.append(next(a for a in attrs if a["metric_id"]==metric and a["period_key"]==period))
    aids=[a["attribute_id"] for a in chosen];selected.update(aids)
    attr_pairs=[("DOC:MSFT:FY2025Q3:10Q",aids[0],"EVIDENCES_ATTRIBUTE"),("DOC:MSFT:FY2025Q3:ECC",aids[1],"EVIDENCES_ATTRIBUTE"),("DOC:MSFT:FY2025Q3:ECC",aids[2],"EVIDENCES_ATTRIBUTE")]
    scope_pairs=[]
    for a in chosen:
        selected.add(a["scope_key"]);scope_pairs.append((a["scope_key"],a["attribute_id"],"HAS_ATTRIBUTE"))
    desired={(assign_map[d],d,"CONTAINS_DOCUMENT") for d in docs}|{(d,e,"EVIDENCES") for d,e in doc_event}|set(event_entity)|set(attr_pairs)|set(scope_pairs)
    actual=[e for e in edges if (e["source_id"],e["target_id"],e["relation_type"]) in desired]
    layer_lists={l:[n for n in selected if nodes[n]["layer"]==l] for l in COLORS}
    fig,ax=plt.subplots(figsize=(18,11),dpi=190);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off");fig.patch.set_facecolor("white")
    xs={"COMMUNITY":.10,"DOCUMENT":.33,"KNOWLEDGE":.61,"ATTRIBUTE":.88}
    for layer,x in xs.items():ax.add_patch(FancyBboxPatch((x-.10,.08),.20,.80,boxstyle="round,pad=.008",fc=FILLS[layer],ec="none"));ax.text(x,.91,layer.title()+" Layer",ha="center",fontsize=14,weight="bold",color=COLORS[layer])
    pos={}
    for layer,items in layer_lists.items():
        items=sorted(items);ys=[.82-i*(.68/max(1,len(items)-1)) for i in range(len(items))] if len(items)>1 else [.50]
        for nid,y in zip(items,ys):
            pos[nid]=(xs[layer],y)
            if layer=="COMMUNITY":txt=compact(comms[nid]["title_en"],34)
            elif layer=="ATTRIBUTE":
                a=next(x for x in chosen if x["attribute_id"]==nid);value=(a["value_low"]+"–"+a["value_high"] if a["value_low"] else a["value_numeric"]);txt=compact(a["metric_name"],27)+"\n"+value+" "+a["unit"]
            else:txt=compact(label_for(nodes[nid]),34)
            box(ax,xs[layer]-.085,y-.035,.17,.07,txt,layer,nodes[nid].get("status")=="CANDIDATE_REVIEW")
    for e in actual:
        if e["source_id"] in pos and e["target_id"] in pos:
            p1,p2=pos[e["source_id"]],pos[e["target_id"]];start=(p1[0]+.085,p1[1]);end=(p2[0]-.085,p2[1]);arrow(ax,start,end,e["relation_type"].replace("_"," ").title(),"#61798A",0)
    ax.text(.03,.975,"Microsoft FY2025 Q3: Real Multi-Document QuadGraph",fontsize=24,weight="bold",color="#102D4F",va="top")
    ax.text(.03,.94,"SEC 10-Q, earnings call and three high-evidence news documents connected to real events, entities and attributes.",fontsize=10.5,color="#5B7282",va="top")
    ax.text(.03,.035,f"{len(selected)} selected real nodes · {len(actual)} displayed real relationships",fontsize=9,color="#5B7282")
    out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,bbox_inches="tight",facecolor="white");plt.close(fig)
