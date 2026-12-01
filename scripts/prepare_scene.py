"""Prepare training-view priors and write v3.4.0 configs for a scene."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.instance_pruning import xyz_sha256
from utils.structure_scene_io import read_colmap, read_ply, sha256_file


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def link_file(source, destination):
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise ValueError(f'{destination} already points to another input')
    else:
        destination.symlink_to(source)


def run(script, *arguments, renderer=False):
    prefix = ['bash', str(ROOT / 'scripts/run.sh')] if renderer else [sys.executable]
    command = prefix + [str(ROOT / script), *map(str, arguments)]
    print(f'Running {Path(script).name}', flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def read_scene(scene):
    images_dir = scene / 'images'
    colmap = scene / 'sparse/0'
    binary_files = [colmap / f'{name}.bin' for name in ('cameras', 'images', 'points3D')]
    cameras = read_colmap(colmap)
    with binary_files[1].open('rb') as stream:
        (registered_count,) = struct.unpack('<Q', stream.read(8))
    if registered_count != len(cameras):
        raise ValueError('Registered images must have unique filename stems')
    ordered = sorted(cameras.values(), key=lambda camera: camera['name'])
    names = [camera['name'] for camera in ordered]
    for index, name in enumerate(names):
        path = Path(name)
        if path.name != name or ',' in name or path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            raise ValueError(f'Expected a flat images directory with PNG/JPEG files: {name}')
        with Image.open(images_dir / name) as image:
            intrinsics = ordered[index]['camera']
            if image.size != (intrinsics['width'], intrinsics['height']):
                raise ValueError(f'Image and camera dimensions differ: {name}')
    train = [Path(name).stem for index, name in enumerate(names) if index % 8 != 0]
    test = [Path(name).stem for index, name in enumerate(names) if index % 8 == 0]
    if len(train) < 2 or train != sorted(train) or test != sorted(test):
        raise ValueError('Use at least two training views and consistently named frame files')
    return images_dir, binary_files, names, dict(train=train, test=test)


def stage_scene(prepared, images, binary_files):
    (prepared / 'sparse/0').mkdir(parents=True, exist_ok=True)
    link_file(images, prepared / 'images')
    for path in binary_files:
        link_file(path, prepared / 'sparse/0' / path.name)


def render_source(scene, source_ply, reference):
    ply = reference / 'point_cloud/iteration_1/point_cloud.ply'
    ply.parent.mkdir(parents=True, exist_ok=True)
    link_file(source_ply, ply)
    (reference / 'cfg_args').write_text(
        "Namespace(sh_degree=3, images='images', depths='', white_background=False, "
        "train_test_exp=False, data_device='cpu')\n"
    )
    run('render.py', '-s', scene, '-m', reference, '--eval', '--iteration', 1,
        '--resolution', 1, '--skip_test', renderer=True)
    return reference / 'train/ours_1/renders'


def build_priors(args, scene, inputs, split, count, source_receipt):
    split_file = inputs / 'split.json'
    train_file = inputs / 'train_frames.txt'
    visibility_manifest = inputs / 'visibility_manifest.json'
    write_json(split_file, split)
    train_file.write_text('\n'.join(split['train']) + '\n')
    write_json(visibility_manifest, source_receipt)

    images, colmap = scene / 'images', scene / 'sparse/0'
    masks, instances = inputs / 'masks', inputs / 'instances'
    profiles, structure = inputs / 'profiles', inputs / 'structure'
    shared = inputs / 'shared'
    instance_cache = inputs / 'instance_cache'
    train_names = ','.join(split['train'])
    mask_options = ['--sam-source', args.mask_source] if args.mask_source else []
    run('scripts/priors/generate_sam_masks.py', '--images', images, '--checkpoint',
        args.mask_checkpoint, '--output', masks, '--device', 'cuda', '--frames', train_names,
        '--resume', *mask_options)
    run('scripts/priors/build_instances.py', '--source', args.source_ply, '--images', images,
        '--colmap', colmap, '--masks', masks, '--output', instances, '--cache', instance_cache,
        '--frames', train_names, '--threads', args.threads, '--resume', '--no-preview')
    tracks = instances / 'mask_tracks.json'
    instance_metadata = instances / 'instance_priors.npz'
    run('prepare_instance_protection.py', '--metadata', instance_metadata, '--catalog',
        instances / 'instance_catalog.json', '--mask_tracks', tracks, '--sam_masks', masks,
        '--train_frames', train_file, '--output_dir', profiles)

    reference = render_source(scene, args.source_ply, inputs / 'reference')
    common = ['--source_ply', args.source_ply, '--images', images, '--colmap', colmap,
              '--sam_masks', masks, '--train_frames', train_file, '--threads', args.threads]
    run('prepare_structure_protection.py', *common, '--instance_profiles',
        profiles / 'instance_profiles.json', '--mask_tracks', tracks, '--instance_metadata',
        instance_metadata, '--teacher_renders', reference, '--output_dir', structure,
        '--visibility_cache', instance_cache, '--final_budget', count)
    common.extend(['--split', split_file, '--visibility_cache', structure / 'visibility_cache'])
    run('prepare_adaptive_metadata.py', *common, '--visibility_manifest', visibility_manifest,
        '--output_dir', shared)
    run('prepare_continuous_boundary.py', *common, '--shared_metadata', shared,
        '--output_dir', inputs / 'continuous_priors')


def emit_configs(scene, inputs, root, args, count):
    for ratio in sorted(set(args.ratios)):
        config = read_json(ROOT / 'configs/v3.4.0/default.json')
        config.update(source_path=str(scene), input_ply=str(args.source_ply),
                      shared_metadata=str(inputs / 'shared'),
                      legacy_structure_roi_dir=str(inputs / 'structure/roi'),
                      continuous_boundary_metadata=str(inputs / 'continuous_priors/continuous_metadata.npz'),
                      pruning_target=round(count / ratio), output_root=str(root / f'{ratio}x'))
        config_path = root / f'{ratio}x.json'
        if config_path.exists() and read_json(config_path) != config:
            raise ValueError(f'Existing config differs: {config_path}')
        if not config_path.exists():
            write_json(config_path, config)
        print(config_path.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True, help='Undistorted RGB/COLMAP scene.')
    parser.add_argument('--source-ply', type=Path, required=True, help='Pretrained SH3 Gaussian PLY.')
    parser.add_argument('--mask-checkpoint', type=Path, required=True, help='ViT-H mask weights.')
    parser.add_argument('--mask-source', type=Path, help='Optional local mask-model checkout.')
    parser.add_argument('--name', required=True, help='Run name used under output/.')
    parser.add_argument('--ratios', type=int, nargs='+', default=[20])
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', args.name):
        parser.error('--name must be a simple directory name')
    if args.threads < 1 or min(args.ratios) < 2:
        parser.error('--threads must be positive and each ratio must be at least 2')
    for key in ('scene', 'source_ply', 'mask_checkpoint', 'mask_source'):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().resolve(strict=True))
    images, binary_files, names, split = read_scene(args.scene)
    ply, _ = read_ply(args.source_ply)
    if len([key for key in ply.dtype.names if key.startswith('f_rest_')]) != 45:
        parser.error('Expected an SH3 Gaussian PLY with 45 higher-order coefficients')
    if round(len(ply) / max(args.ratios)) < 1:
        parser.error('A requested ratio leaves an empty model')
    xyz = np.column_stack([ply[k] for k in ('x', 'y', 'z')]).astype(np.float32)
    count = len(ply)
    source_receipt = dict(source_ply_sha256=sha256_file(args.source_ply), source_xyz_sha256=xyz_sha256(xyz))
    del ply, xyz
    identity = dict(version='v3.4.0', scene=str(args.scene), ply=str(args.source_ply), **source_receipt,
                    mask_checkpoint=str(args.mask_checkpoint),
                    mask_checkpoint_sha256=sha256_file(args.mask_checkpoint),
                    mask_source=str(args.mask_source), colmap={p.name: sha256_file(p) for p in binary_files},
                    images={name: sha256_file(images / name) for name in names}, split=split)
    root = (ROOT / 'output' / args.name).resolve()
    if (ROOT / 'output').resolve() not in root.parents:
        raise ValueError('Run output must be under output/')
    inputs = root / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    with (inputs / '.prepare.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        request = inputs / 'prepare_request.json'
        if request.exists() and read_json(request) != identity:
            raise ValueError('Inputs changed. Choose a fresh run name.')
        write_json(request, identity)
        scene = inputs / 'scene'
        stage_scene(scene, images, binary_files)
        complete = inputs / 'prepare_complete.json'
        if not complete.exists():
            build_priors(args, scene, inputs, split, count, source_receipt)
            write_json(complete, dict(source_count=count, train_views=len(split['train']),
                                     test_views=len(split['test'])))
        emit_configs(scene, inputs, root, args, count)


if __name__ == '__main__':
    main()
