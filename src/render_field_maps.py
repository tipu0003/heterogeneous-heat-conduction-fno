"""Regenerate the seven article field figures from the archived native Q1 data.

python src/render_field_maps.py --root . --output figures

The root contains experiments/evaluation_test. Its original FEM*.json files define
the prescribed cases, panel order, full data ranges and variable associations.
The VTU files retain nodal values, discontinuous cell coefficients and the
quadrature-derived cell averages. No model is refitted by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib import colors, ticker
from matplotlib.collections import LineCollection
import numpy as np
import pyvista as pv

WIDTH_MM = 160.0
TEXT = "#152234"
CONTOUR = "#293d50"

# Each tuple contains panel titles, row labels and optional case-error summaries.
LAYOUT = {
    "FEM01": (
        ["Conductivity and mesh", "Heat source", "Temperature", "Conductive flux"],
        ["", ""], [None]*4),
    "FEM02": (
        ["Finite element", "FE-CoNO", "Factored-energy FNO"]*2,
        [r"Temperature $u$", r"Fluctuation $u-\mu$"],
        [None, "mass", "mass", None, "fluct", "fluct"]),
    "FEM03": (
        ["Finite element", "FE-CoNO", "Factored-energy FNO",
         "FE-CoNO", "Factored-energy FNO", "FNO + two G12 cycles"],
        [r"Flux magnitude $|\bar{\mathbf{j}}|$", "Cell RMS flux error"],
        [None]*3 + ["flux"]*3),
    "FEM04": (
        ["FE-CoNO", "Factored-energy FNO", "FNO + two G12 cycles",
         "First correction", "Second correction", "Energy reduction"],
        [r"Error-energy density $d_E$", ""],
        ["spatial_energy"]*3 + [None]*3),
    "FEM05": (
        ["Cooling coefficient", "Net heat generation", "Reference fluctuation",
         "Factored-energy FNO", "FNO + two G12 cycles", "Galerkin G24"],
        ["", r"Temperature error $v-u_h$"], [None]*3 + ["fluct"]*3),
    "FEM06": (
        ["Conductivity and mesh", "Harmonic basis", "Reference fluctuation",
         "Geometric, FNO start", "Enriched, zero start", "Enriched, FNO start",
         "Geometric, FNO start", "Enriched, zero start", "Enriched, FNO start"],
        ["", r"Error-energy density $d_E$", "Cell RMS flux error"],
        [None]*3 + ["spatial_energy"]*3 + ["flux"]*3),
    "FEM07": (
        ["Finite element", "FE-CoNO", "Factored-energy FNO",
         "FE-CoNO", "Factored-energy FNO", "FNO + two G12 cycles"],
        [r"Fluctuation $u-\mu$", r"Temperature error $v-u_h$"],
        [None]*3 + ["fluct"]*3),
}
METRICS = {"mass": r"E_{\rm full}", "fluct": "E_0", "flux": "E_j", "spatial_energy": "E_K"}
SCALE_SYMBOLS = {"k": "$k$", "q": "$q$", "temperature": "$u$",
                 "flux": r"$|\bar{\mathbf{j}}|$", "beta": r"$\beta$",
                 "net": r"$q-\beta\bar{u}_e$", "fluctuation": r"$u-\mu$",
                 "reference_fluctuation": r"$u-\mu$", "harmonic_basis": r"$\phi_1$",
                 "change": r"$\Delta u$", "energy_difference": r"$d_{E,0}-d_{E,2}$"}
PALETTES = {
    "k": "YlGnBu", "beta": "YlGnBu", "q": "OrRd", "temperature": "YlOrRd",
    "flux": "YlGnBu", "flux_error": "YlOrRd", "energy": "YlOrRd",
    "barrier_energy_error": "YlOrRd", "barrier_flux_error": "YlOrRd",
    "harmonic_basis": "PuBuGn",
}
FIGURE_PREFIX = {"test_id": "ordinary", "test_material": "material",
                 "test_weak": "weak cooling", "test_spatial": "spatial cooling",
                 "test_barrier": "barrier"}


def case_metrics(path):
    """Read the archived metrics for the prescribed index-zero fields."""
    result = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["index"] == "0":
                result[row["dataset"], row["method"]] = {
                    k: 100.0 * float(row[k]) for k in METRICS}
    return result


def nodal(grid, name):
    return np.asarray(grid.point_data[name], dtype=float)


def cell_scalar(grid, name):
    return np.asarray(grid.cell_data[name], dtype=float)


def cell_flux(grid, method, nodes):
    if method != "reference":
        return cell_scalar(grid, f"stable_{method}_heat_flux")[:, :2]
    # Average of a bilinear Q1 gradient on a square equals its center value.
    u = nodal(grid, "reference_fluctuation").reshape(nodes, nodes)
    bl, br, tr, tl = u[:-1, :-1], u[:-1, 1:], u[1:, 1:], u[1:, :-1]
    grad = np.stack((br-bl + tr-tl, tl-bl + tr-br), axis=-1) * ((nodes-1)/2)
    return -grid.cell_data["conductivity"][:, None] * grad.reshape(-1, 2)


def panel_values(grid, panel, nodes):
    key = panel["field"]
    if key == "factored_energy_cycle12-factored_energy":
        return nodal(grid, "factored_energy_cycle12_fluctuation") - nodal(grid, "factored_energy_fluctuation")
    if key == "factored_energy_cycle12x2-factored_energy_cycle12":
        return nodal(grid, "factored_energy_cycle12x2_fluctuation") - nodal(grid, "factored_energy_cycle12_fluctuation")
    if key == "factored_energy:energy_error-factored_energy_cycle12x2:energy_error":
        return cell_scalar(grid, "stable_factored_energy_energy_error_density") - cell_scalar(grid, "stable_factored_energy_cycle12x2_energy_error_density")
    if ":" not in key:
        return nodal(grid, key) if panel["association"] == "point" else cell_scalar(grid, key)
    method, field = key.split(":")
    if field == "temperature":
        return nodal(grid, "temperature" if method == "reference" else method + "_temperature")
    if field == "fluctuation":
        return nodal(grid, method + "_fluctuation")
    if field == "error":
        return nodal(grid, method + "_fluctuation") - nodal(grid, "reference_fluctuation")
    if field == "flux":
        return np.linalg.norm(cell_flux(grid, method, nodes), axis=1)
    suffix = {"energy_error": "energy_error_density", "flux_error": "flux_error_rms"}[field]
    return cell_scalar(grid, f"stable_{method}_{suffix}")


def sample_q1(nodes, samples=512):
    """Evaluate the nodal bilinear shape functions at actual raster pixel centers."""
    point = (np.arange(samples) + 0.5) * (nodes.shape[0]-1) / samples
    index = point.astype(int)
    s = point-index
    a, b, c, d = (nodes[np.ix_(index+i, index+j)] for i,j in ((0,0),(0,1),(1,1),(1,0)))
    return (1-s[:, None])*((1-s)*a + s*b) + s[:, None]*((1-s)*d + s*c)


def nice_ticks(norm):
    if isinstance(norm, colors.LogNorm):
        exp = np.arange(np.ceil(np.log10(norm.vmin)), np.floor(np.log10(norm.vmax))+1)
        return 10.0**exp[::2 if len(exp)>5 else 1]
    candidates = ticker.MaxNLocator(nbins=4, steps=[1,2,2.5,5,10]).tick_values(norm.vmin, norm.vmax)
    return candidates[(candidates >= norm.vmin-1e-14) & (candidates <= norm.vmax+1e-14)]


def draw_bar(fig, rect, cmap, norm, horizontal, symbol=None):
    axis=fig.add_axes(rect)
    ticks=nice_ticks(norm)
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=axis,
                     orientation="horizontal" if horizontal else "vertical",ticks=ticks)
    bar.outline.set_linewidth(.35)
    bar.outline.set_edgecolor("#566878")
    axis.minorticks_off()
    axis.tick_params(length=2, width=.45, labelsize=7.0, pad=1.6, colors=TEXT)
    if isinstance(norm, colors.LogNorm):
        bar.formatter=ticker.LogFormatterMathtext()
    else:
        bar.formatter=ticker.FuncFormatter(lambda val,_: (f"{val:.4g}" if val else "0").replace("-", "−"))
    bar.update_ticks()
    if symbol:
        axis.set_xlabel(symbol,fontsize=7.7,labelpad=0.5)


def render(meta, native, metrics, output):
    stem=meta["name"]
    prefix=stem[:5]
    panels=meta["panels"]
    labels,row_names,measure=LAYOUT[prefix]
    cols=2 if prefix=="FEM01" else 3
    rows=len(panels)//cols
    nodes=round(np.sqrt(native.n_points)); n=nodes-1
    assert nodes**2 == native.n_points and n**2 == native.n_cells
    base_dataset=panels[0]["case"].replace("_first_case.npz","")
    assert int(native.field_data["case_index"][0])==0
    assert int(native.field_data["parameter_seed"][0])==panels[0]["seed"]
    common_row=[len({p["group"] for p in panels[r*cols:(r+1)*cols]})==1 for r in range(rows)]
    geom= {2:(14,57,14),3:(13,42.5,3.0)}
    left,size,gap=geom[cols]
    is_annotated=[any(measure[r*cols:(r+1)*cols]) for r in range(rows)]
    # Height, origin and all typography are fixed in print millimetres/points.
    top_band=[9.1 if a else 5.2 for a in is_annotated]
    lower_band=[3.0 if s else 13.3 for s in common_row]
    lower_band[-1]+=6.2 if common_row[-1] else 10.2
    height=sum(top_band)+sum(lower_band)+rows*size+(rows-1)*3.5+1
    fig=plt.figure(figsize=(WIDTH_MM/25.4,height/25.4))
    def rect(x,y,w,h):
        return [x/WIDTH_MM,y/height,w/WIDTH_MM,h/height]
    def text(x,y,*args,**kw):
        return fig.text(x/WIDTH_MM,y/height,*args,**kw)
    info=[]
    yc=height-.6
    for row in range(rows):
        yc-=top_band[row]
        bottom=yc-size
        rowpanels=panels[row*cols:(row+1)*cols]
        norms={}; cmaps={}
        for ci,p in enumerate(rowpanels):
            idx=row*cols+ci
            x=left+ci*(size+gap)
            norm=(colors.LogNorm if p["logarithmic"] else colors.Normalize)(*p["range"])
            cmap=PALETTES.get(p["group"],"RdBu_r")
            norms[p["group"]]=norm;cmaps[p["group"]]=cmap
            v=panel_values(native,p,nodes)
            limits=np.array([v.min(),v.max()])
            if not np.allclose(limits,[p["raw_min"],p["raw_max"]], rtol=2e-8,atol=2e-12):
                raise ValueError(f"Field extrema disagree for {stem}({p['panel']}): {limits}")
            if limits[0] < norm.vmin-2e-12 or limits[1]>norm.vmax+2e-12:
                raise ValueError(f"Color range clips data in {stem}({p['panel']})")
            ax=fig.add_axes(rect(x,bottom,size,size),aspect="equal")
            axisvals=np.linspace(0,1,nodes)
            if p["association"]=="point":
                data=v.reshape(nodes,nodes)
                ax.imshow(sample_q1(data),origin="lower",extent=(0,1,0,1),interpolation="none",cmap=cmap,norm=norm)
                if (p["field"].endswith((":temperature",":fluctuation")) or p["group"]=="harmonic_basis"):
                    levels=nice_ticks(norm)
                    levels=levels[(levels>limits[0]) & (levels<limits[1])]
                    if len(levels):
                        # Compute contour intersections on an eightfold refinement of the bilinear field.
                        fine=np.linspace(0,1,8*n+1)
                        fine_values=np.array([np.interp(fine,axisvals,r) for r in data])
                        fine_values=np.array([np.interp(fine,axisvals,r) for r in fine_values.T]).T
                        ax.contour(fine,fine,fine_values,levels=levels,colors=CONTOUR,linewidths=.33,alpha=.56,linestyles="solid")
            else:
                data=v.reshape(n,n)
                ax.imshow(data,origin="lower",extent=(0,1,0,1),interpolation="none",cmap=cmap,norm=norm)
            if p["group"]=="k":
                seg=[[(t,0),(t,1)] for t in axisvals]+[[(0,t),(1,t)] for t in axisvals]
                ax.add_collection(LineCollection(seg,colors="#243b43",linewidths=.18,alpha=.26))
            if p["field"].endswith(":flux"):
                vec=cell_flux(native,p["field"].split(":")[0],nodes).reshape(n,n,2)
                take=np.arange(2,n,4)
                xx,yy=np.meshgrid((take+.5)/n,(take+.5)/n)
                arrow=vec[np.ix_(take,take)]
                quiv=ax.quiver(xx,yy,arrow[:,:,0],arrow[:,:,1],angles="xy",scale_units="xy",
                    scale=p["vector_scale"]/.145,pivot="mid",width=.0042,headwidth=3.3,
                    headlength=3.9,headaxislength=3.4,color="#142b34",minlength=0)
                quiv.set_path_effects([effects.withStroke(linewidth=.53,foreground="white",alpha=.94)])
            ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1])
            ax.set_xticklabels(["0","0.5","1"]);ax.set_yticklabels(["0","0.5","1"])
            ax.tick_params(bottom=row==rows-1,labelbottom=row==rows-1,left=ci==0,labelleft=ci==0,
                           labelsize=6.8,length=1.9,width=.45,pad=1.2,colors=TEXT)
            for spine in ax.spines.values():
                spine.set(linewidth=.36,color="#384b55")
            title_y=yc+1.55+(3.3 if is_annotated[row] else 0)
            text(x,title_y,f"({p['panel']})",fontsize=8.2,fontweight="bold",ha="left",va="bottom")
            text(x+5.25,title_y,labels[idx],fontsize=8,ha="left",va="bottom")
            metric=measure[idx];metric_value=None
            if metric:
                method=p["field"].split(":")[0]
                metric_value=metrics[base_dataset,method][metric]
                digits=3 if metric_value<.1 else 2 if metric_value<10 else 1
                text(x+5.25,yc+.75,fr"${METRICS[metric]}={metric_value:.{digits}f}\%$",
                     fontsize=7,ha="left",va="bottom")
            info.append((stem,p["panel"],p["field"],p["raw_min"],p["raw_max"],metric,metric_value))
        if row_names[row]:
            text(2.7,bottom+size/2,row_names[row],fontsize=8.1,rotation=90,va="center",ha="center")
        if common_row[row]:
            group=rowpanels[0]["group"]
            draw_bar(fig,rect(left+cols*size+(cols-1)*gap+2.1,bottom,2.05,size),
                     cmaps[group],norms[group],False)
        else:
            # Adjacent panels using the same physical scale share one legend.
            start=0
            for stop in range(1,cols+1):
                group=rowpanels[start]["group"]
                if stop<cols and rowpanels[stop]["group"]==group:
                    continue
                group_width=(stop-start)*size+(stop-start-1)*gap
                cwidth=min(.77*group_width,57.0)
                cx=left+start*(size+gap)+(group_width-cwidth)/2
                cy=bottom-4.7-(7.4 if row==rows-1 else 0)
                draw_bar(fig,rect(cx,cy,cwidth,1.85),cmaps[group],norms[group],True,SCALE_SYMBOLS[group])
                start=stop
        if row==rows-1:
            # The shared coordinate annotation is clear independently of the legend layout.
            text(left+size/2,(bottom-5.7),"$x$",fontsize=7.5,ha="center",va="top")
        yc=bottom-lower_band[row]-3.5
    # All coordinates span the same nondimensional unit square.
    top=height-.6-top_band[0]
    text(left-5.5,top+1.0,"$y$",fontsize=7.5,ha="center",va="bottom")
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/(stem+".pdf"),dpi=400,facecolor="white",metadata={
        "Title":stem.replace("_"," "), "Subject":"Nondimensional Q1 fields on the unit square. " + meta["caption"]})
    plt.close(fig)
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    root=args.root/"experiments/evaluation_test";native=root/"native_figures"
    metrics=case_metrics(root/"per_case.csv")
    mpl.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":8,
        "text.color":TEXT,"axes.labelcolor":TEXT,"pdf.fonttype":42,"pdf.compression":6})
    summary=[]
    for file in sorted(native.glob("FEM*.json")):
        meta=json.loads(file.read_text());case=meta["panels"][0]["case"].replace(".npz",".vtu")
        mesh=pv.read(native/"vtk_display_fields"/case)
        summary.extend(render(meta,mesh,metrics,args.output))
    if {r[0][:5] for r in summary} != set(LAYOUT):
        raise ValueError("All seven original figure manifests are required")
    with (args.output/"field_panel_values.csv").open("w",newline="") as handle:
        writer=csv.writer(handle);writer.writerow(["Figure","Panel","Field","Minimum","Maximum",
                                                   "Relative error type","Relative error (%)"])
        writer.writerows(summary)


if __name__=="__main__":
    main()
