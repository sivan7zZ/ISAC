#!/usr/bin/env python3
"""Label-free, frozen-geometry 3DGS instance regions from SAM and COLMAP.

Only raw RGB, a raw pretrained Gaussian PLY, COLMAP and automatically generated
SAM masks are accepted. No class IDs or annotation files are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from scene_io import read_ply, read_colmap, sha256_file, colors_for_ids
from cpu_visibility import prepare_from_ply, render_visibility


def log(s):
    print(time.strftime('%H:%M:%S'),s,flush=True)


def json_write(path,data):
    tmp=Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(path)


def build_observations(raw,gaussians,cameras,frames,args,cache):
    n=len(raw);v=len(frames)
    observations=np.lib.format.open_memmap(cache/'observations.npy',mode='w+',dtype=np.int32,shape=(v,n))
    weights=np.lib.format.open_memmap(cache/'observation_weights.npy',mode='w+',dtype=np.float16,shape=(v,n))
    observations[:]=0;weights[:]=0
    nodes=[dict(node_id=0,view=-1,local_region=0)]
    view_stats=[]
    for vi,stem in enumerate(frames):
        maskfile=Path(args.masks)/(stem+'.npz')
        deadline=time.monotonic()+args.mask_wait_seconds
        while not maskfile.exists():
            if time.monotonic()>deadline:raise RuntimeError(f'Timed out waiting for {maskfile}')
            time.sleep(2)
        with np.load(maskfile,allow_pickle=False) as z:
            labels=z['labels'];qualities=z['region_quality'];areas=z['region_area'];boxes=z['region_bbox']
            meta=json.loads(str(z['metadata_json']))
        nr=int(labels.max())
        if nr!=len(qualities):raise ValueError(f'Nonconsecutive SAM region map: {stem}')
        if labels.shape!=(cameras[stem]['camera']['height'],cameras[stem]['camera']['width']):
            raise ValueError('Mask/camera native image size mismatch')
        image=Image.open(Path(args.images)/cameras[stem]['name']).convert('RGB')
        sam_config=json.loads((Path(args.masks)/'config.json').read_text())
        if meta.get('config_fingerprint')!=sam_config['fingerprint']:
            raise ValueError(f'SAM cache settings mismatch: {stem}')
        if meta.get('image_sha256')!=sha256_file(Path(args.images)/cameras[stem]['name']):
            raise ValueError(f'SAM cache RGB content mismatch: {stem}')
        native_rgb=np.asarray(image,dtype=np.float32)/255
        pixels=np.bincount(labels.ravel(),minlength=nr+1)
        sums=np.column_stack([np.bincount(labels.ravel(),weights=native_rgb[:,:,j].ravel(),minlength=nr+1)
                              for j in range(3)])
        means=sums/np.maximum(pixels,1)[:,None]
        offset=len(nodes)-1
        for local in range(1,nr+1):
            nodes.append(dict(node_id=offset+local,view=vi,frame=stem,local_region=local,
                              quality=float(qualities[local-1]),area=int(areas[local-1]),
                              bbox=boxes[local-1].tolist(),mean_rgb=means[local].tolist()))
        camera_fingerprint=hashlib.sha256(json.dumps(dict(R=cameras[stem]['R'].tolist(),
                t=cameras[stem]['t'].tolist(),intrinsics=cameras[stem]['camera']),sort_keys=True).encode()).hexdigest()
        fingerprint=dict(source_sha256=args.source_sha256,mask_sha256=sha256_file(maskfile),
                         camera=camera_fingerprint,renderer='cpu-alpha-contribution-v3',
                         purity=args.mask_purity,min_total=args.min_contribution)
        framecache=cache/(stem+'_evidence.npz')
        hit=False
        if args.resume and framecache.exists():
            with np.load(framecache,allow_pickle=False) as z:
                if json.loads(str(z['fingerprint']))==fingerprint:
                    indices=z['indices'];local=z['local_region'];confidence=z['weight'];stats=json.loads(str(z['stats']))
                    hit=True
        if not hit:
            rendered=render_visibility(gaussians,cameras[stem],label_map=labels,
                                       max_radius=None,threads=args.threads)
            target=rendered['mask_target']
            total=rendered['mask_total_weight']
            matched=rendered['mask_matched_weight']
            purity=matched/np.maximum(total,1e-10)
            take=(target>0)&(total>=args.min_contribution)&(purity>=args.mask_purity)
            indices=np.flatnonzero(take).astype(np.int32)
            local=target[indices].astype(np.int32)
            strength=np.sqrt(matched[indices])/(np.sqrt(matched[indices])+.25)
            confidence=(purity[indices]*qualities[local-1]*strength).astype(np.float32)
            stats=dict(frame=stem,regions=nr,direct_observations=len(indices),
                       mean_purity=float(purity[indices].mean()) if len(indices) else 0,
                       native_shape=list(labels.shape),renderer=rendered['stats'],
                       sam_statistics=meta.get('statistics',meta.get('stats',{})))
            np.savez_compressed(framecache,indices=indices,local_region=local,weight=confidence.astype(np.float16),
                                fingerprint=np.asarray(json.dumps(fingerprint,sort_keys=True)),
                                stats=np.asarray(json.dumps(stats)))
            # Max-contributor maps are for a transparent, independently inspectable preview.
            if vi % 7==0:
                np.savez_compressed(cache/(stem+'_visibility.npz'),id_map=rendered['id_map'],
                                    contribution=rendered['contribution'],depth=rendered['depth'],alpha=rendered['alpha'])
        # SAM keeps its statistics at metadata's top level, independently of
        # cached renderer evidence. Restore them on both fresh and resumed runs.
        stats['sam_statistics']={k:meta[k] for k in ['raw_proposals','selected_proposals','regions',
            'labeled_pixels','labeled_fraction','ambiguous_pixels','proposal_status_counts'] if k in meta}
        observations[vi,indices]=offset+local
        weights[vi,indices]=confidence
        view_stats.append(stats)
        log(f'{stem}: {nr} SAM regions, {len(indices):,} contribution-supported Gaussians'+(' [cached]' if hit else ''))
        observations.flush();weights.flush()
        json_write(cache/'observation_progress.json',dict(completed_views=vi+1,total_views=v,last_frame=stem))
    json_write(cache/'nodes.json',nodes);json_write(cache/'view_stats.json',view_stats)
    return observations,weights,nodes,view_stats


class Tracks:
    def __init__(self,nodes):
        self.parent=np.arange(len(nodes),dtype=np.int32)
        self.views=[{n['view']} for n in nodes]
    def find(self,x):
        while self.parent[x]!=x:
            self.parent[x]=self.parent[self.parent[x]];x=int(self.parent[x])
        return int(x)
    def join(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return True
        if self.views[a]&self.views[b]:return False
        self.parent[b]=a;self.views[a]|=self.views[b]
        return True


def pair_views(cameras,frames,neighbors):
    centers=np.array([-cameras[s]['R'].T@cameras[s]['t'] for s in frames])
    nn=cKDTree(centers).query(centers,k=min(len(frames),neighbors+1))[1]
    pairs=set()
    if nn.ndim==1:nn=nn[:,None]
    for a in range(len(frames)):
        for b in nn[a]:
            if int(b)!=a:pairs.add(tuple(sorted((a,int(b)))))
    return sorted(pairs)


def associate(observations,nodes,cameras,frames,args):
    count=len(nodes);support=np.zeros(count,dtype=np.int64)
    for row in observations:support+=np.bincount(row,minlength=count)
    pairs=pair_views(cameras,frames,args.camera_neighbors)
    links=[]
    for a,b in pairs:
        av,bv=observations[a],observations[b]
        common=(av>0)&(bv>0)
        if common.sum()<args.match_min_points:continue
        pair,inter=np.unique(av[common].astype(np.int64)*count+bv[common],return_counts=True)
        aa,bb=pair//count,pair%count
        na=np.bincount(av[common],minlength=count);nb=np.bincount(bv[common],minlength=count)
        dice=2*inter/(na[aa]+nb[bb])
        best_a={};best_b={};second_a={};second_b={}
        for i in np.argsort(-dice,kind='stable'):
            x,y=int(aa[i]),int(bb[i])
            if x not in best_a:best_a[x]=(y,float(dice[i]))
            elif x not in second_a:second_a[x]=float(dice[i])
            if y not in best_b:best_b[y]=(x,float(dice[i]))
            elif y not in second_b:second_b[y]=float(dice[i])
        for x,y,n,score in zip(aa,bb,inter,dice):
            x,y=int(x),int(y)
            if n<args.match_min_points or score<args.match_dice:continue
            if best_a[x][0]!=y or best_b[y][0]!=x:continue
            if min(score-second_a.get(x,0),score-second_b.get(y,0))<args.match_margin:continue
            links.append(dict(a=x,b=y,overlap=int(n),dice=float(score)))
    tracks=Tracks(nodes)
    for link in sorted(links,key=lambda e:(e['dice'],e['overlap']),reverse=True):
        link['accepted']=tracks.join(link['a'],link['b'])
    grouped={}
    for nid in range(1,count):
        if support[nid]>=args.node_min_points:grouped.setdefault(tracks.find(nid),[]).append(nid)
    mapping=np.zeros(count,dtype=np.int32)
    for iid,root in enumerate(sorted(grouped,key=lambda r:min(grouped[r])),1):
        mapping[grouped[root]]=iid
    log(f'{count-1} local regions -> {int(mapping.max())} supported global tracks; '
        f'{sum(e["accepted"] for e in links)}/{len(links)} links accepted across {len(pairs)} view pairs')
    return mapping,links,support


def fuse_instances(observations,weights,mapping,args):
    rows=[];cols=[];data=[]
    n=observations.shape[1]
    for vi in range(observations.shape[0]):
        mapped=mapping[observations[vi]]
        idx=np.flatnonzero(mapped>0).astype(np.int32)
        rows.append(idx);cols.append(mapped[idx]);data.append(np.asarray(weights[vi,idx],dtype=np.float32))
    rr=np.concatenate(rows);cc=np.concatenate(cols);dd=np.concatenate(data)
    shape=(n,int(mapping.max())+1)
    score=coo_matrix((dd,(rr,cc)),shape=shape).tocsr()
    count=coo_matrix((np.ones(len(rr),np.uint8),(rr,cc)),shape=shape).tocsr()
    del rr,cc,dd,rows,cols,data
    row_index=np.repeat(np.arange(n),np.diff(score.indptr))
    max_score=score.max(axis=1).toarray().ravel()
    total=np.asarray(score.sum(axis=1)).ravel()
    winner=(score.data==max_score[row_index])&(score.data>0)
    chosen_row,first=np.unique(row_index[winner],return_index=True)
    ids=np.zeros(n,dtype=np.int32);ids[chosen_row]=score.indices[winner][first]
    winning_views=np.zeros(n,dtype=np.uint8)
    winning_views[chosen_row]=count[chosen_row,ids[chosen_row]].A1
    observed=np.asarray(count.sum(axis=1)).ravel().astype(np.uint8)
    agreement=max_score/np.maximum(total,1e-8)
    accepted=(winning_views>=args.min_instance_views)&(agreement>=args.vote_agreement)
    ids[~accepted]=0
    confidence=(agreement*(.45+.55*(1-np.exp(-winning_views.astype(np.float32)/3)))).astype(np.float32)
    confidence[~accepted]=0
    # Remove tracks that never collect enough stable Gaussian seeds. They may
    # represent a small part or segmentation noise; do not turn them into quotas.
    sizes=np.bincount(ids,minlength=shape[1]);bad=sizes<args.min_instance_points;bad[0]=False
    dropped=bad[ids]
    ids[dropped]=0;confidence[dropped]=0
    log(f'Fused {int((ids>0).sum()):,} direct points; {int(np.count_nonzero(sizes>=args.min_instance_points))-int(sizes[0]>=args.min_instance_points)} retained tracks')
    return ids,confidence,observed,winning_views


def propagate(xyz,rgb,ids,confidence,observations,mapping,args):
    """Sparse, bounded geometry/color graph with multi-view cannot-link tests."""
    n=len(xyz);source=np.where(ids>0,1,0).astype(np.uint8)
    if not np.any(ids>0):raise RuntimeError('No supported multi-view instances; inspect masks/visibility')
    tree=cKDTree(xyz)
    sample=np.linspace(0,n-1,min(n,20000),dtype=int)
    d,_=tree.query(xyz[sample],k=9,workers=args.threads)
    radius=float(np.clip(3*np.median(d[:,-1]),.005,.02))
    rows=[];cols=[];vals=[];total_edges=0;blocked=0
    for start in range(0,n,150000):
        stop=min(n,start+150000)
        d,nn=tree.query(xyz[start:stop],k=9,workers=args.threads)
        rr=np.repeat(np.arange(start,stop,dtype=np.int32),8);cc=nn[:,1:].ravel().astype(np.int32)
        dist=d[:,1:].ravel()
        color=np.linalg.norm(rgb[rr]-rgb[cc],axis=1)
        take=(dist<=radius)&(rr!=cc)&(color<=args.color_edge_threshold)
        rr,cc,dist,color=rr[take],cc[take],dist[take],color[take]
        total_edges+=len(rr)
        conflict=np.zeros(len(rr),dtype=np.uint8);agree=np.zeros(len(rr),dtype=np.uint8)
        for vi in range(observations.shape[0]):
            # Disjoint source masks are boundaries even when a tiny mask's
            # global track has been discarded for insufficient support.
            a=observations[vi,rr];b=observations[vi,cc]
            both=(a>0)&(b>0)
            conflict+=(both&(a!=b));agree+=(both&(a==b))
        permit=(conflict==0)|((conflict<=1)&(agree>=4*conflict))
        # Never directly connect seeds from two distinct stable instances.
        permit&=~((ids[rr]>0)&(ids[cc]>0)&(ids[rr]!=ids[cc]))
        blocked+=int((~permit).sum())
        rows.append(rr[permit]);cols.append(cc[permit])
        vals.append(np.maximum(dist[permit],1e-9)*(1+2*color[permit]))
    graph=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
    del rows,cols,vals
    seeds=np.flatnonzero(ids>0)
    distance,_,nearest=dijkstra(graph,directed=False,indices=seeds,min_only=True,return_predecessors=True)
    missing=np.flatnonzero(ids==0)
    keep=np.isfinite(distance[missing])&(distance[missing]<=args.propagation_factor*radius)
    chosen=missing[keep];seed=nearest[chosen]
    ids[chosen]=ids[seed]
    confidence[chosen]=np.minimum(.45,confidence[seed]*.65*np.exp(-distance[chosen]/(3*radius)))
    source[chosen]=2
    log(f'Graph: radius={radius:.5f}, {blocked:,}/{total_edges:,} candidate edges blocked; '
        f'{len(chosen):,} propagated, {int((ids==0).sum()):,} unresolved')
    return ids,confidence,source,dict(radius=radius,max_geodesic_distance=args.propagation_factor*radius,
                                     candidate_edges=total_edges,blocked_edges=blocked,retained_edges=int(graph.nnz))


def write_ply(path,raw,header,ids,confidence,views,source,colored=False):
    added=[('instance_id','<i4'),('instance_confidence','<f4'),('instance_views','u1'),('instance_source','u1')]
    dtype=np.dtype(raw.dtype.descr+added)
    props=('property int instance_id\nproperty float instance_confidence\n'
           'property uchar instance_views\nproperty uchar instance_source\n')
    comment=('comment label_free_automatic_region_instances_not_ground_truth\n'
             'comment instance_id 0=unresolved positive=global_region_id\n'
             'comment instance_source 0=unresolved 1=multiview_SAM_contribution 2=constrained_graph_propagation\n')
    h=header.replace(b'element vertex',comment.encode()+b'element vertex',1).replace(b'end_header',props.encode()+b'end_header',1)
    colors=colors_for_ids(ids) if colored else None
    with open(path,'wb') as f:
        f.write(h)
        for start in range(0,len(raw),100000):
            stop=min(len(raw),start+100000);block=np.empty(stop-start,dtype=dtype)
            for key in raw.dtype.names:block[key]=raw[key][start:stop]
            block['instance_id']=ids[start:stop];block['instance_confidence']=confidence[start:stop]
            block['instance_views']=views[start:stop];block['instance_source']=source[start:stop]
            if colored:
                for j in range(3):block[f'f_dc_{j}']=(colors[start:stop,j]/255-.5)/.28209479177387814
                for key in raw.dtype.names:
                    if key.startswith('f_rest_'):block[key]=0
            f.write(block.tobytes())


def catalog(xyz,ids,confidence,source,frames,nodes,mapping):
    regions=[]
    order=np.argsort(ids,kind='stable');sorted_ids=ids[order]
    starts=np.flatnonzero(np.r_[True,sorted_ids[1:]!=sorted_ids[:-1]])
    ends=np.r_[starts[1:],len(ids)]
    for start,stop in zip(starts,ends):
        idx=order[start:stop];iid=int(ids[idx[0]])
        if iid==0:continue
        ns=[node for node in nodes[1:] if mapping[node['node_id']]==iid]
        views=sorted({node['frame'] for node in ns})
        direct=int((source[idx]==1).sum());propagated=int((source[idx]==2).sum())
        regions.append(dict(instance_id=iid,gaussian_count=len(idx),direct_count=direct,propagated_count=propagated,
                            mean_confidence=float(confidence[idx].mean()),views=views,
                            source_nodes=[node['node_id'] for node in ns],min_xyz=xyz[idx].min(axis=0).tolist(),
                            max_xyz=xyz[idx].max(axis=0).tolist(),
                            needs_review=bool(len(views)<3 or direct<100 or propagated>direct or confidence[idx].mean()<.45)))
    return regions


def make_preview(ids,frames,cameras,cache,args,output,gaussians=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    palette=colors_for_ids(np.arange(int(ids.max())+1))
    picks=[frames[i] for i in [0,len(frames)//2,(len(frames)*4)//5]]
    fig,axes=plt.subplots(3,2,figsize=(16,13.5))
    for row,stem in enumerate(picks):
        # Stored at every seventh frame; use nearest cached view for preview.
        index=frames.index(stem);stem=frames[(index//7)*7]
        path=cache/(stem+'_visibility.npz')
        if not path.exists():
            if gaussians is None:raise FileNotFoundError(path)
            rendered=render_visibility(gaussians,cameras[stem],max_radius=None,threads=args.threads)
            np.savez_compressed(path,id_map=rendered['id_map'],contribution=rendered['contribution'],
                                depth=rendered['depth'],alpha=rendered['alpha'])
        with np.load(path,allow_pickle=False) as z:dominant=z['id_map']
        image=Image.open(Path(args.images)/cameras[stem]['name']).convert('RGB')
        assigned=np.zeros(dominant.shape,dtype=np.int32);valid=dominant>=0
        assigned[valid]=ids[dominant[valid]]
        axes[row,0].imshow(image);axes[row,1].imshow(palette[assigned])
        axes[row,0].set_title(stem+' / original RGB');axes[row,1].set_title('Automatic instance IDs / max-contribution rendering')
        for ax in axes[row]:ax.axis('off')
    fig.tight_layout();fig.savefig(output/'instance_preview.png',dpi=125,bbox_inches='tight');plt.close(fig)


def main(args):
    output=Path(args.output);cache=Path(args.cache)
    output.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
    raw,header=read_ply(args.source)
    if {'semantic_id', 'instance_id'} & set(raw.dtype.names):
        raise ValueError('Expected an unlabeled Gaussian PLY')
    args.source_sha256=sha256_file(args.source)
    xyz=np.column_stack([raw[k] for k in ['x','y','z']]).astype(np.float32)
    rgb=np.clip(.5+.28209479177387814*np.column_stack([raw[f'f_dc_{j}'] for j in range(3)]),0,1).astype(np.float32)
    cameras=read_colmap(args.colmap)
    frames=sorted(stem for stem,c in cameras.items() if (Path(args.images)/c['name']).exists())
    if args.frames:frames=[s for s in frames if s in args.frames.split(',')]
    if len(frames)<2:raise ValueError('At least two input camera views required')
    log(f'Raw Gaussian count {len(raw):,}; {len(frames)} RGB/COLMAP views; no semantic inputs')
    gaussians=prepare_from_ply(raw)
    obs,weights,nodes,views=build_observations(raw,gaussians,cameras,frames,args,cache)
    mapping,links,node_support=associate(obs,nodes,cameras,frames,args)
    ids,confidence,observed,winning=fuse_instances(obs,weights,mapping,args)
    ids,confidence,source,graph_stats=propagate(xyz,rgb,ids,confidence,obs,mapping,args)
    # Compact only surviving instance IDs; dropped polygon tracks map to 0.
    positive=np.unique(ids[ids>0]);relabel=np.zeros(int(mapping.max())+1,dtype=np.int32)
    relabel[positive]=np.arange(1,len(positive)+1)
    ids=relabel[ids];mapping=relabel[mapping]
    regions=catalog(xyz,ids,confidence,source,frames,nodes,mapping)
    log(f'Exporting {len(regions)} automatic regions and {int((ids>0).sum()):,} labeled Gaussians')
    write_ply(output/'instance_3dgs.ply',raw,header,ids,confidence,observed,source)
    write_ply(output/'instance_colors_3dgs.ply',raw,header,ids,confidence,observed,source,colored=True)
    xyz_hash=hashlib.sha256(np.ascontiguousarray(xyz,dtype='<f4').tobytes()).hexdigest()
    np.savez_compressed(output/'instance_priors.npz',instance_ids=np.where(ids>0,ids,-1),
                        instance_confidence=confidence,instance_views=observed,instance_source=source,
                        source_xyz_sha256=np.asarray(xyz_hash))
    json_write(output/'instance_catalog.json',regions)
    with open(output/'instance_catalog.csv','w') as f:
        fields=['instance_id','gaussian_count','direct_count','propagated_count','mean_confidence','needs_review']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(regions)
    json_write(output/'mask_tracks.json',dict(nodes=[dict(node,instance_id=int(mapping[node['node_id']]),
              supported_gaussians=int(node_support[node['node_id']])) for node in nodes[1:]],links=links))
    sam_config=json.loads((Path(args.masks)/'config.json').read_text())
    label_sources=[dict(type='rgb_images',path=str(Path(args.images).resolve())),
                   dict(type='colmap',path=str(Path(args.colmap).resolve())),
                   dict(type='raw_gaussian_ply',path=str(Path(args.source).resolve()),sha256=args.source_sha256),
                   dict(type='sam_pretrained_checkpoint',path=sam_config['checkpoint'],sha256=sam_config['checkpoint_sha256']),
                   dict(type='automatically_generated_sam_masks',path=str(Path(args.masks).resolve()),
                        config_fingerprint=sam_config['fingerprint'])]
    report=dict(label_status='automatic_class_agnostic_region_pseudo_labels',label_sources=label_sources,
                gaussian_count=len(raw),region_count=len(regions),view_count=len(frames),sam_region_count=len(nodes)-1,
                assigned_points=int((ids>0).sum()),unresolved_points=int((ids==0).sum()),
                direct_points=int((source==1).sum()),propagated_points=int((source==2).sum()),
                assigned_fraction=float((ids>0).mean()),source_xyz_sha256=xyz_hash,
                needs_review_regions=sum(r['needs_review'] for r in regions),parameters=vars(args),
                graph=graph_stats,views=views,sam_config=sam_config,
                instance_source_codes={'0':'unresolved','1':'multi_view_SAM_alpha_contribution','2':'constrained_graph_propagation'},
                visibility='CPU anisotropic Gaussian ellipses, front-to-back alpha compositing, all contributing splats; native pixel grid',
                limitations=['Automatic masks can split one object into parts or merge touching objects.',
                  'Region IDs have no semantic category names; contiguous surfaces are regions.',
                  'CPU rendering is a reference approximation, not bitwise native CUDA rasterizer output.',
                  'Graph completion is heuristic; uncertain or unseen points may remain instance 0.',
                  'Coverage and internal validation do not measure instance segmentation accuracy.'])
    report['sam_summary']=dict(frames=len(views),
        raw_proposals=sum(v['sam_statistics']['raw_proposals'] for v in views),
        disjoint_regions=sum(v['sam_statistics']['regions'] for v in views),
        mean_labeled_pixel_fraction=float(np.mean([v['sam_statistics']['labeled_fraction'] for v in views])))
    manifest=[]
    for stem in frames:
        maskfile=Path(args.masks)/(stem+'.npz')
        with np.load(maskfile,allow_pickle=False) as z:meta=json.loads(str(z['metadata_json']))
        manifest.append(dict(frame=stem,rgb_path=str((Path(args.images)/cameras[stem]['name']).resolve()),
            rgb_sha256=meta['image_sha256'],mask_path=str(maskfile.resolve()),
            mask_config_fingerprint=meta['config_fingerprint'],mask_sha256=sha256_file(maskfile)))
    json_write(output/'input_manifest.json',manifest)
    report['per_frame_input_manifest']='input_manifest.json'
    json_write(output/'instance_report.json',report)
    if not args.no_preview:make_preview(ids,frames,cameras,cache,args,output,gaussians=gaussians)
    log(f'Done: {len(regions)} regions; coverage {report["assigned_fraction"]:.2%}')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True);p.add_argument('--images',required=True);p.add_argument('--colmap',required=True)
    p.add_argument('--masks',required=True);p.add_argument('--output',required=True);p.add_argument('--cache',required=True)
    p.add_argument('--frames',default='');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--mask-wait-seconds',type=int,default=1200)
    p.add_argument('--mask-purity',type=float,default=.6);p.add_argument('--min-contribution',type=float,default=.02)
    p.add_argument('--camera-neighbors',type=int,default=14)
    p.add_argument('--match-min-points',type=int,default=25);p.add_argument('--match-dice',type=float,default=.5)
    p.add_argument('--match-margin',type=float,default=.03);p.add_argument('--node-min-points',type=int,default=15)
    p.add_argument('--min-instance-views',type=int,default=2);p.add_argument('--vote-agreement',type=float,default=.6)
    p.add_argument('--min-instance-points',type=int,default=50)
    p.add_argument('--color-edge-threshold',type=float,default=.35);p.add_argument('--propagation-factor',type=float,default=8)
    p.add_argument('--resume',action='store_true');p.add_argument('--no-preview',action='store_true')
    return p


if __name__=='__main__':main(parser().parse_args())
