import sys, numpy as np, open3d as o3d
IN=sys.argv[1]; OUT=sys.argv[2]
def log(*a): print("[CLEANM]",*a); sys.stdout.flush()
m=o3d.io.read_triangle_mesh(IN)
log("in V",len(m.vertices),"F",len(m.triangles))
# remove small floater clusters
tl,cnt,area=m.cluster_connected_triangles(); tl=np.asarray(tl); cnt=np.asarray(cnt)
big=cnt.max(); keep_small=np.isin(tl, np.where(cnt < max(2000, big*0.02))[0])
m.remove_triangles_by_mask(keep_small); m.remove_unreferenced_vertices()
log("after despeckle F",len(m.triangles),"clusters kept",int((cnt>=max(2000,big*0.02)).sum()))
# taubin smooth to reduce dense-stereo gravel noise (preserves volume)
m=m.filter_smooth_taubin(number_of_iterations=12)
m.remove_degenerate_triangles(); m.remove_duplicated_triangles(); m.remove_duplicated_vertices()
m.remove_non_manifold_edges()
m.compute_vertex_normals()
V=np.asarray(m.vertices); ext=V.max(0)-V.min(0)
log("FINAL V",len(m.vertices),"F",len(m.triangles),"ext",np.round(ext,3).tolist(),"watertight",m.is_watertight())
o3d.io.write_triangle_mesh(OUT, m); log("wrote",OUT)
