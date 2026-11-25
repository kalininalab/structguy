"""Turns a CDI spec of the NVIDIA GPUs (nvidia-ctk cdi generate --format=json) into plain podman arguments
(--device, -v, -e), one per line, for podman versions whose CDI support cannot read the spec of the installed
driver (e.g. podman 4.9 with a stale /etc/cdi/nvidia.yaml). The symlink hooks become extra bind mounts and the
ldcache hook becomes LD_LIBRARY_PATH."""
import json
import os
import sys

spec = json.load(open(sys.argv[1]))
edits = [spec.get('containerEdits', {})] + [d.get('containerEdits', {}) for d in spec['devices'] if d['name'] == 'all']
args, mounts, lib_dirs = [], {}, set()
for edit in edits:
    for node in edit.get('deviceNodes', []):
        args += ['--device', f"{node.get('hostPath', node['path'])}:{node['path']}"]
    for mount in edit.get('mounts', []):
        mounts[mount['containerPath']] = mount['hostPath']
    for env in edit.get('env', []):
        args += ['-e', env]
    for hook in edit.get('hooks', []):
        hook_args = hook.get('args', [])
        if 'create-symlinks' not in hook_args:
            continue
        links = []
        for i, word in enumerate(hook_args):
            if word == '--link' and i + 1 < len(hook_args):
                links.append(hook_args[i + 1])
            elif word.startswith('--link='):
                links.append(word[len('--link='):])
        for link in links:
            target, path = link.split('::')
            if not os.path.isabs(target):
                target = os.path.join(os.path.dirname(path), target)
            if os.path.exists(target):
                mounts.setdefault(path, os.path.realpath(target))
for container_path, host_path in sorted(mounts.items()):
    if ':' in container_path or ':' in host_path:
        # -v cannot express these (the /dev/dri/by-path links); not needed for CUDA
        continue
    args += ['-v', f'{host_path}:{container_path}:ro']
    if '.so' in os.path.basename(container_path):
        lib_dirs.add(os.path.dirname(container_path))
args += ['-e', 'LD_LIBRARY_PATH=' + ':'.join(sorted(lib_dirs))]
print('\n'.join(args))
