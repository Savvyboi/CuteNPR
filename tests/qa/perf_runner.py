"""Performance & memory QA benchmark runner for CuteNPR."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
from typing import Any

from .lookdev_scenes import ensure_lookdev_scene

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def run_perf_qa(blender_exe: str, quick: bool = False) -> dict[str, Any]:
    """Run sync, resolution scaling, preset cost, switch/hot-reload latency, and orbit RSS benchmarks."""
    t_start = time.perf_counter()
    lookdev_blend = ensure_lookdev_scene(blender_exe, force=False)
    warmup = 3 if quick else 5
    iters = 8 if quick else 15
    orbit_frames = 30 if quick else 60

    marker = "__QA_PERF_JSON__:"
    expr = f"""
import sys, os, json, time, ctypes, ctypes.wintypes, bpy
import numpy as np
from pathlib import Path

sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
from addon.daemon import get_daemon, shutdown_daemon, resolve_shader_dir
from addon.sync import SceneSynchronizer
from addon.nodes.graph_tree import serialize_graph

if sys.platform == 'win32':
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ('cb', ctypes.wintypes.DWORD),
            ('PageFaultCount', ctypes.wintypes.DWORD),
            ('PeakWorkingSetSize', ctypes.c_size_t),
            ('WorkingSetSize', ctypes.c_size_t),
            ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
            ('QuotaPagedPoolUsage', ctypes.c_size_t),
            ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
            ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
            ('PagefileUsage', ctypes.c_size_t),
            ('PeakPagefileUsage', ctypes.c_size_t),
        ]
    _psapi = ctypes.WinDLL('psapi')
    _kernel32 = ctypes.WinDLL('kernel32')
    def get_rss_mb(pid):
        h = _kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
        if not h:
            return 0.0
        try:
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if _psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024.0 * 1024.0)
            return 0.0
        finally:
            _kernel32.CloseHandle(h)
else:
    def get_rss_mb(pid):
        try:
            with open(f'/proc/{{pid}}/status', 'r', encoding='utf-8') as fh:
                for line in fh:
                    if line.startswith('VmRSS:'):
                        return float(line.split()[1]) / 1024.0
        except OSError:
            pass
        return 0.0

def stats_ms(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return {{
        'mean_ms': round(float(arr.mean()), 2),
        'p50_ms': round(float(np.percentile(arr, 50)), 2),
        'p95_ms': round(float(np.percentile(arr, 95)), 2),
        'min_ms': round(float(arr.min()), 2),
        'max_ms': round(float(arr.max()), 2),
    }}

addon.register()
scene = bpy.context.scene
scene.frame_set(1)
scene.render.engine = 'CUTE_NPR'
daemon = get_daemon()
sync = SceneSynchronizer()
shader_dir = resolve_shader_dir()

try:
    # Cold start & cold sync
    daemon.ensure_session(640, 480, pixel_format='rgba32f', max_aovs=4)
    anime_json = (shader_dir / 'presets' / 'anime.json').read_text(encoding='utf-8')
    daemon.request({{'type': 'SetRenderGraph', 'graph_json': anime_json}})
    dg = bpy.context.evaluated_depsgraph_get()
    t0 = time.perf_counter()
    sync.sync(daemon, dg, 640, 480, region_3d=None)
    cold_sync_ms = (time.perf_counter() - t0) * 1000.0

    # Warm sync (10 camera-only calls)
    warm_samples = []
    for _ in range(10):
        t0 = time.perf_counter()
        sync.sync(daemon, dg, 640, 480, region_3d=None)
        warm_samples.append((time.perf_counter() - t0) * 1000.0)
    warm_sync_ms = float(np.mean(warm_samples))

    # Parse adapter line from stderr
    adapter = 'Unknown'
    for line in daemon.stderr_tail.splitlines():
        if 'Adapter:' in line:
            adapter = line.split('Adapter:', 1)[1].strip()
            break

    # 1. Resolution scaling (rgba32f matching Blender 5.1 viewport + rgba8 at 1280x720)
    res_configs = [
        (320, 240, 'rgba32f'),
        (640, 480, 'rgba32f'),
        (1280, 720, 'rgba32f'),
        (1920, 1080, 'rgba32f'),
        (1280, 720, 'rgba8'),
    ]
    res_results = []
    fid = 1
    for w, h, fmt in res_configs:
        daemon.ensure_session(w, h, pixel_format=fmt, max_aovs=4)
        byte_len = w * h * (16 if fmt == 'rgba32f' else 4)
        for _ in range({warmup}):
            fid += 1
            daemon.render_frame(fid, requested_aovs=['Combined'])
        gpu_times = []
        tot_times = []
        for _ in range({iters}):
            fid += 1
            t0 = time.perf_counter()
            resp = daemon.render_frame(fid, requested_aovs=['Combined'])
            off = int(resp['aov_offsets']['Combined'])
            mv = daemon.read_aov_view(off, byte_len)
            try:
                _ = np.frombuffer(mv, dtype='<f4' if fmt == 'rgba32f' else np.uint8).copy()
            finally:
                mv.release()
            tot_times.append((time.perf_counter() - t0) * 1000.0)
            gpu_times.append(float(resp.get('render_time_ms', 0.0)))
        gs = stats_ms(gpu_times)
        ts = stats_ms(tot_times)
        fps = round(1000.0 / max(ts['mean_ms'], 0.01), 1)
        res_results.append({{
            'label': f'{{w}}x{{h}} ({{fmt}})',
            'width': w,
            'height': h,
            'format': fmt,
            'gpu': gs,
            'total': ts,
            'ipc_overhead_ms': round(max(ts['mean_ms'] - gs['mean_ms'], 0.0), 2),
            'fps': fps,
        }})

    # 2. Preset cost breakdown at 1280x720 (rgba32f)
    daemon.ensure_session(1280, 720, pixel_format='rgba32f', max_aovs=4)
    nt = bpy.data.node_groups.new('PerfCustom', 'CuteNPRRenderGraphTree')
    sh = nt.nodes.new('CuteNPRShadowsNode')
    lit = nt.nodes.new('CuteNPRLightingNode')
    cw = nt.nodes.new('CuteNPRCustomWGSL_toon_rim_hatch')
    ed = nt.nodes.new('CuteNPREdgeDetectNode')
    fa = nt.nodes.new('CuteNPRForwardAlphaNode')
    taa = nt.nodes.new('CuteNPRTaaNode')
    out = nt.nodes.new('CuteNPROutputNode')
    nt.links.new(sh.outputs['Shadow Atlas'], lit.inputs['Shadow Atlas'])
    nt.links.new(lit.outputs['Lit Color'], cw.inputs['Color'])
    nt.links.new(cw.outputs['Color'], ed.inputs['Color'])
    nt.links.new(ed.outputs['Color'], fa.inputs['Color'])
    nt.links.new(fa.outputs['Color'], taa.inputs['Color'])
    nt.links.new(taa.outputs['Color'], out.inputs['Combined'])

    preset_graphs = [
        ('Anime Cel', anime_json),
        ('Ink & Hatch', (shader_dir / 'presets' / 'ink.json').read_text(encoding='utf-8')),
        ('Painterly', (shader_dir / 'presets' / 'painterly.json').read_text(encoding='utf-8')),
        ('Custom WGSL', json.dumps(serialize_graph(nt, use_taa=True))),
    ]
    preset_results = []
    for label, gjson in preset_graphs:
        daemon.request({{'type': 'SetRenderGraph', 'graph_json': gjson}})
        for _ in range({warmup}):
            fid += 1
            daemon.render_frame(fid, requested_aovs=['Combined'])
        gpu_times = []
        tot_times = []
        for _ in range({iters}):
            fid += 1
            t0 = time.perf_counter()
            resp = daemon.render_frame(fid, requested_aovs=['Combined'])
            off = int(resp['aov_offsets']['Combined'])
            mv = daemon.read_aov_view(off, 1280 * 720 * 16)
            try:
                _ = np.frombuffer(mv, dtype='<f4').copy()
            finally:
                mv.release()
            tot_times.append((time.perf_counter() - t0) * 1000.0)
            gpu_times.append(float(resp.get('render_time_ms', 0.0)))
        gs = stats_ms(gpu_times)
        ts = stats_ms(tot_times)
        preset_results.append({{
            'label': label,
            'gpu': gs,
            'total': ts,
            'fps': round(1000.0 / max(ts['mean_ms'], 0.01), 1),
        }})

    # 3. Preset switch latency (< 100 ms budget)
    daemon.ensure_session(640, 480, pixel_format='rgba32f', max_aovs=4)
    switch_results = []
    for label, pname in [('ink', 'ink'), ('painterly', 'painterly'), ('anime', 'anime')]:
        gjson = (shader_dir / 'presets' / f'{{pname}}.json').read_text(encoding='utf-8')
        t0 = time.perf_counter()
        daemon.request({{'type': 'SetRenderGraph', 'graph_json': gjson}})
        fid += 1
        daemon.render_frame(fid, requested_aovs=['Combined'])
        dt = (time.perf_counter() - t0) * 1000.0
        switch_results.append({{'preset': label, 'latency_ms': round(dt, 2), 'budget_ms': 100.0}})

    # 4. Live WGSL hot-reload latency (< 200 ms budget)
    tmp_wgsl = shader_dir / 'custom' / '_qa_perf_hotreload.wgsl'
    hotreload_ms = None
    try:
        tmp_wgsl.write_text(
            '// @node_name: "QA Perf Hot"\\n// @category: "Test"\\n'
            '@fragment\\nfn fs_main(in: VsOut) -> @location(0) vec4<f32> {{\\n'
            '    return vec4<f32>(0.9, 0.2, 0.2, 1.0);\\n}}\\n',
            encoding='utf-8',
        )
        hot_graph = {{
            'name': 'PerfHot',
            'resources': [{{'name': 'out', 'format': 'Rgba16Float'}}],
            'passes': [
                {{'id': 'gbuf', 'kind': 'gbuffer', 'inputs': {{}}, 'outputs': {{'albedo': 'g_albedo', 'normal': 'g_normal', 'ids': 'g_ids', 'motion': 'g_motion', 'depth': 'g_depth'}}, 'params': {{}}}},
                {{'id': 'hot', 'kind': 'custom_wgsl', 'inputs': {{'color': 'g_albedo'}}, 'outputs': {{'color': 'out'}}, 'params': {{}}, 'wgsl_path': 'custom/_qa_perf_hotreload.wgsl'}},
            ],
            'final_output': 'out',
            'aovs': {{'Combined': 'out'}},
        }}
        daemon.request({{'type': 'SetRenderGraph', 'graph_json': json.dumps(hot_graph)}})
        fid += 1
        daemon.render_frame(fid, requested_aovs=['Combined'])
        time.sleep(0.05)
        tmp_wgsl.write_text(
            '// @node_name: "QA Perf Hot"\\n// @category: "Test"\\n'
            '@fragment\\nfn fs_main(in: VsOut) -> @location(0) vec4<f32> {{\\n'
            '    return vec4<f32>(0.2, 0.9, 0.3, 1.0);\\n}}\\n',
            encoding='utf-8',
        )
        for _ in range(20):
            time.sleep(0.025)
            fid += 1
            t0 = time.perf_counter()
            r = daemon.render_frame(fid, requested_aovs=['Combined'])
            dt = (time.perf_counter() - t0) * 1000.0
            if r.get('hot_reloaded'):
                hotreload_ms = round(dt, 2)
                break
    finally:
        if tmp_wgsl.exists():
            tmp_wgsl.unlink()

    # 5. Orbit stability & RSS memory trace at 640x480
    daemon.ensure_session(640, 480, pixel_format='rgba32f', max_aovs=4)
    daemon.request({{'type': 'SetRenderGraph', 'graph_json': anime_json}})
    orbit_trace = []
    rss_trace = []
    for i in range({orbit_frames}):
        scene.frame_set((i % 12) + 1)
        dg = bpy.context.evaluated_depsgraph_get()
        t0 = time.perf_counter()
        sync.sync(daemon, dg, 640, 480, region_3d=None)
        fid += 1
        resp = daemon.render_frame(fid, requested_aovs=['Combined'])
        tot = (time.perf_counter() - t0) * 1000.0
        orbit_trace.append({{
            'frame': i + 1,
            'gpu_ms': round(float(resp.get('render_time_ms', 0.0)), 2),
            'total_ms': round(tot, 2),
        }})
        if i == 0 or (i + 1) % 5 == 0 or i == {orbit_frames} - 1:
            rss = get_rss_mb(daemon._proc.pid) if daemon._proc is not None else 0.0
            rss_trace.append({{'frame': i + 1, 'rss_mb': round(rss, 2)}})

    rss_delta = round(rss_trace[-1]['rss_mb'] - rss_trace[min(1, len(rss_trace) - 1)]['rss_mb'], 2) if len(rss_trace) >= 2 else 0.0
    out = {{
        'adapter': adapter,
        'cold_sync_ms': round(cold_sync_ms, 2),
        'warm_sync_ms': round(warm_sync_ms, 2),
        'resolutions': res_results,
        'presets_720p': preset_results,
        'preset_switch': switch_results,
        'hot_reload_ms': hotreload_ms,
        'hot_reload_budget_ms': 200.0,
        'orbit_trace': orbit_trace,
        'rss_trace': rss_trace,
        'rss_delta_mb': rss_delta,
        'rss_budget_mb': 32.0,
    }}
    print({repr(marker)} + json.dumps(out))
finally:
    shutdown_daemon()
    addon.unregister()
"""
    res = subprocess.run(
        [
            blender_exe,
            "--factory-startup",
            "--background",
            str(lookdev_blend),
            "--python-exit-code",
            "1",
            "--python-expr",
            expr,
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Performance QA benchmark failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    payload: dict[str, Any] | None = None
    for line in res.stdout.splitlines():
        if line.startswith(marker):
            payload = json.loads(line[len(marker) :])
            break
    if payload is None:
        raise RuntimeError(f"Perf runner did not emit results marker.\nSTDOUT:\n{res.stdout}")

    checks = []
    max_switch = max((s["latency_ms"] for s in payload["preset_switch"]), default=0.0)
    checks.append(
        {
            "id": "perf_preset_switch",
            "name": "Preset Switch Latency (< 100 ms)",
            "category": "perf",
            "passed": max_switch < 100.0,
            "summary": f"max={max_switch:.2f} ms",
        }
    )
    hr = payload["hot_reload_ms"]
    checks.append(
        {
            "id": "perf_hot_reload",
            "name": "WGSL Hot-Reload Latency (< 200 ms)",
            "category": "perf",
            "passed": hr is not None and hr < 200.0,
            "summary": f"{hr:.2f} ms" if hr is not None else "no hot_reloaded event",
        }
    )
    rss_d = float(payload["rss_delta_mb"])
    checks.append(
        {
            "id": "perf_rss_stability",
            "name": f"Orbit Memory Stability (< 32 MB, {orbit_frames} frames)",
            "category": "perf",
            "passed": rss_d < 32.0,
            "summary": f"delta={rss_d:+.2f} MB",
        }
    )

    payload["checks"] = checks
    payload["passed"] = all(c["passed"] for c in checks)
    payload["duration_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
    return payload
