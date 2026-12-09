"""Standalone Editorial HTML Run Report & QA Visualization Generator."""
from __future__ import annotations

import html
import json
import time
from pathlib import Path


def generate_episode_run_report(
    blueprint,
    project_state: dict,
    output_html: str | Path,
    audio_metrics: dict | None = None,
    compute_telemetry: dict | None = None,
    subtitle_summary: dict | None = None,
) -> dict:
    """Emit a self-contained shareable HTML report with timeline, beat pacing, motion scores & loudness metrics."""
    out_p = Path(output_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    title = html.escape(getattr(blueprint, "title", "Untitled Episode") or "Untitled Episode")
    pid = html.escape(getattr(blueprint, "project_id", "project") or "project")
    lang = html.escape(getattr(blueprint, "language", "en") or "en")
    scenes = list(getattr(blueprint, "scenes", []) or [])
    total_dur = sum(float(getattr(s, "locked_audio_duration_sec", None) or getattr(s, "estimated_duration_sec", 0.0)) for s in scenes)

    audio = audio_metrics or {}
    compute = compute_telemetry or {}
    subs = subtitle_summary or {}

    vo_lufs = audio.get("vo_lufs", -16.0)
    music_lufs = audio.get("music_lufs", -24.0)
    backend = html.escape(str(compute.get("backend", "local_25d")))
    lang_mode = html.escape(str(subs.get("mode", "English Only")))
    lang_lock_ok = bool(subs.get("language_lock_ok", True))

    # Gather micro-shot rows
    shot_rows: list[str] = []
    beat_bars: list[str] = []
    static_warnings = 0
    total_shots = 0

    for sc in scenes:
        sc_dur = float(getattr(sc, "locked_audio_duration_sec", None) or getattr(sc, "estimated_duration_sec", 4.0))
        pct_w = max(6.0, round((sc_dur / max(0.5, total_dur)) * 100.0, 1))
        stage = html.escape(str(getattr(sc, "beat_stage", "Action")))
        ground_ok = bool(getattr(sc, "grounding_ok", True))
        beat_bars.append(
            f'<div class="beat-seg" style="width:{pct_w}%;" title="Scene {sc.scene_id} ({stage}) • {sc_dur:.1f}s">'
            f'<div class="beat-stage">{stage}</div>'
            f'<div class="beat-dur">{sc_dur:.1f}s</div>'
            f'</div>'
        )
        subs_list = list(getattr(sc, "sub_shots", []) or [])
        if subs_list:
            for sh in subs_list:
                total_shots += 1
                ms = getattr(sh, "motion_score", None)
                m_warn = bool(getattr(sh, "motion_warning", False))
                if m_warn:
                    static_warnings += 1
                ms_txt = f"{ms:.2f}" if ms is not None else "n/a"
                status_cls = "pill-warn" if m_warn else "pill-ok"
                status_lbl = "Static Alert" if m_warn else ("Pass" if ms is not None else html.escape(sh.status))
                locks = html.escape(", ".join([*(sh.character_locks or []), *(sh.prop_locks or [])]) or "Scene defaults")
                shot_rows.append(
                    f"<tr>"
                    f"<td><code>{html.escape(sh.shot_id)}</code></td>"
                    f"<td>Scene {sc.scene_id} ({stage})</td>"
                    f"<td>{sh.duration_sec:.2f}s</td>"
                    f"<td><code>{html.escape(sh.camera_move)}</code></td>"
                    f"<td>{locks}</td>"
                    f"<td>{ms_txt}</td>"
                    f"<td><span class='pill {status_cls}'>{status_lbl}</span></td>"
                    f"<td>{'Grounded' if ground_ok else 'Warning'}</td>"
                    f"</tr>"
                )
        else:
            total_shots += 1
            sc_state = project_state.get("scenes", {}).get(str(sc.scene_id), {})
            ms = sc_state.get("motion_score")
            ms_txt = f"{ms:.2f}" if isinstance(ms, (int, float)) else "n/a"
            shot_rows.append(
                f"<tr>"
                f"<td><code>s{sc.scene_id:03d}</code></td>"
                f"<td>Scene {sc.scene_id} ({stage})</td>"
                f"<td>{sc_dur:.2f}s</td>"
                f"<td><code>{html.escape(getattr(sc, 'camera_move', 'push_in'))}</code></td>"
                f"<td>Scene defaults</td>"
                f"<td>{ms_txt}</td>"
                f"<td><span class='pill pill-ok'>{html.escape(str(sc_state.get('video', 'done')))}</span></td>"
                f"<td>{'Grounded' if ground_ok else 'Warning'}</td>"
                f"</tr>"
            )

    generated_utc = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    telemetry_json = html.escape(json.dumps({"project_id": pid, "backend": backend, "audio": audio, "subtitle": subs}, indent=2))

    report_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Creator Studio QA Report — {title}</title>
<style>
  :root {{
    --bg: #F6F4EF;
    --card: #FFFFFF;
    --ink: #1C1917;
    --muted: #57534E;
    --accent: #B45309;
    --line: #E7E5E4;
    --ok-bg: #ECFDF5;
    --ok-ink: #14532D;
    --warn-bg: #FEF2F2;
    --warn-ink: #991B1B;
  }}
  body {{
    margin: 0;
    padding: 32px 24px;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  .hdr {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 22px 26px;
    margin-bottom: 18px;
  }}
  .eyebrow {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--accent); font-weight: 700; }}
  h1 {{ margin: 4px 0 6px 0; font-family: Georgia, serif; font-size: 28px; font-weight: 500; }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
  .kpi-lbl {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 18px 22px; margin-bottom: 18px; }}
  h2 {{ margin: 0 0 12px 0; font-size: 16px; font-weight: 700; }}
  .timeline {{ display: flex; gap: 6px; align-items: stretch; overflow-x: auto; padding-bottom: 4px; }}
  .beat-seg {{
    min-width: 72px;
    background: #FAF9F6;
    border: 1px solid var(--line);
    border-top: 3px solid var(--accent);
    border-radius: 8px;
    padding: 8px 10px;
  }}
  .beat-stage {{ font-size: 12px; font-weight: 700; }}
  .beat-dur {{ font-size: 11px; color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--line); }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }}
  .pill-ok {{ background: var(--ok-bg); color: var(--ok-ink); }}
  .pill-warn {{ background: var(--warn-bg); color: var(--warn-ink); }}
  pre {{ background: #FAF9F6; border: 1px solid var(--line); border-radius: 8px; padding: 12px; font-size: 12px; overflow-x: auto; }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="hdr">
      <div class="eyebrow">Creator Studio QA Run Report</div>
      <h1>{title}</h1>
      <div class="meta">Project ID: <code>{pid}</code> · Language: <strong>{lang.upper()}</strong> ({lang_mode}) · Generated {generated_utc}</div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">Duration</div><div class="kpi-val">{total_dur:.1f}s</div></div>
      <div class="kpi"><div class="kpi-lbl">Scenes / Micro-Shots</div><div class="kpi-val">{len(scenes)} / {total_shots}</div></div>
      <div class="kpi"><div class="kpi-lbl">Audio Loudness</div><div class="kpi-val">VO {vo_lufs:.1f} / BGM {music_lufs:.1f} LUFS</div></div>
      <div class="kpi"><div class="kpi-lbl">Compute Backend</div><div class="kpi-val">{backend}</div></div>
      <div class="kpi"><div class="kpi-lbl">Language Lock</div><div class="kpi-val">{'Locked' if lang_lock_ok else 'Warnings'}</div></div>
      <div class="kpi"><div class="kpi-lbl">Static Shot Alerts</div><div class="kpi-val">{static_warnings}</div></div>
    </div>

    <div class="card">
      <h2>Chronological Beat Pacing</h2>
      <div class="timeline">{''.join(beat_bars)}</div>
    </div>

    <div class="card">
      <h2>Micro-Shot Contact &amp; Motion Validation</h2>
      <table>
        <thead>
          <tr><th>Shot</th><th>Beat</th><th>Duration</th><th>Camera</th><th>Locks</th><th>Motion Diff</th><th>Status</th><th>Grounding</th></tr>
        </thead>
        <tbody>
          {''.join(shot_rows)}
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>Render &amp; Audio Telemetry</h2>
      <pre>{telemetry_json}</pre>
    </div>
  </div>
</body>
</html>
"""
    out_p.write_text(report_html, encoding="utf-8")
    return {
        "report_path": str(out_p),
        "total_duration_sec": round(total_dur, 2),
        "scenes_count": len(scenes),
        "shots_count": total_shots,
        "static_warnings": static_warnings,
    }
