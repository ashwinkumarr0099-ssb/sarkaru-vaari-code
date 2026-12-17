"""Offline QShield HTML export. The network record and activity are independent."""
from html import escape


def render(explanation, results, demo):
    ranked = sorted((r for r in results if r["score"]), key=lambda r: -r["score"])
    pending = sum(r["score"] is None for r in results)
    source = "Synthetic activity demo" if demo else "Supplied activity CSV"
    cards = []
    for r in ranked[:15]:
        signals = "".join(
            f'<tr><td>{s["feature"].replace("_", " ").title()}</td><td>{s["value"]:g}</td>'
            f'<td>{s["baseline"]:g}</td><td>{s["trigger"]:g}</td></tr>'
            for s in r["signals"])
        cards.append(f"""<article><strong>{r['severity']} · {r['score']}/100</strong>
        <h3>{r['kind'].title()} · {escape(r['entity'])}</h3>
        <small>{r['start'][:16].replace('T',' ')} UTC · {r['history_size']} earlier windows</small>
        <table><thead><tr><th>Signal</th><th>Observed</th><th>Median</th><th>Trigger</th>
        </tr></thead><tbody>{signals}</tbody></table></article>""")
    e = explanation
    effects = ""
    for x in e["contributions"]:
        v = x["contribution"]
        size = min(50, abs(v)*50)
        left = 50 if v >= 0 else 50-size
        color = "#b74727" if v >= 0 else "#087b73"
        effects += f"""<tr><td>{x['feature']}</td><td>{x['reference']:.8g}</td>
        <td>{x['value']:.8g}</td><td class="bar"><div style="margin-left:{left}%;width:{size}%;
        background:{color};height:10px"></div></td><td>{v:+.4f}</td></tr>"""
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>QShield | Investigation report</title>
    <style>
    *{{box-sizing:border-box}}body{{margin:auto;max-width:920px;padding:4%;font:16px/1.5
    system-ui,sans-serif;color:#163144;background:#f4f7f8}}header{{border-top:5px solid #097b73;
    padding-top:14px}}h1,h2,h3,p{{margin:6px 0}}h1{{font-size:clamp(26px,4vw,40px);
    letter-spacing:-1px}}h2{{margin-top:24px;font-size:22px}}h3{{font-size:17px}}
    b{{color:#076c63}}article{{background:white;padding:18px;margin:12px 0;
    border:1px solid #d1dfe4;border-radius:10px;break-inside:avoid;overflow:auto}}
    small,footer{{color:#496272}}strong{{float:right;color:#923b20}}table{{width:100%;
    border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;margin:10px 0}}
    th,td{{text-align:right;padding:7px;border-bottom:1px solid #e2ebed}}th:first-child,
    td:first-child{{text-align:left}}th{{color:#496272;font-weight:500}}.bar{{width:32%;
    background:linear-gradient(90deg,transparent 49.6%,#a0b2bd 49.6% 50.4%,transparent 50.4%)}}
    @media print{{body{{padding:0;font-size:13px;background:white}}*{{print-color-adjust:exact}}}}
    </style><header><b>QSHIELD &nbsp; / &nbsp; OFFLINE REVIEW</b>
    <h1>Investigation report</h1>These panels examine separate inputs.
    No link between the network record, user and host has been established.</header>
    <h2>01 &nbsp; Network prediction</h2>
    <article><strong>{e['prediction']} · {e['score']:.4f}</strong>
    <h3>{e['model']} · simulated circuit</h3>
    <small>Threshold {e['threshold']:.4f} · Reference score {e['reference_score']:.4f}
    · {escape(e['reference_source'])}</small>
    <table><thead><tr><th>Feature</th><th>Reference</th><th>Input</th>
    <th>Lower ← 0 → Higher</th><th>Effect</th></tr></thead><tbody>{effects}</tbody></table>
    <small>Signed Shapley contributions sum to the difference from the reference.
    These explain the model score, not causality or a confirmed incident.</small></article>
    <h2>02 &nbsp; User and system activity</h2><b>{source}</b>
    <p>{len(results)} windows · {pending} with insufficient history · {len(ranked)} flagged.
    Showing {len(cards)} highest-scoring windows.</p>
    {''.join(cards)}
    <footer>Activity scores are rule-based review priorities. Compare unusual values with
    scheduled jobs and authorized activity before escalating. This is an offline snapshot.</footer>
    </html>"""
