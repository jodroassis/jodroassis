"""Gera o cabeçalho animado do README: um k-means de verdade, iteração por iteração.

Uso: python assets/gerar_header.py
"""
from pathlib import Path

import numpy as np

W, H = 1200, 380
PASSO = 1.1  # segundos por iteração
TEMAS = {
    "dark": dict(texto="#F0F3F6", suave="#9BA5B1", neutro="#59636E", cores=["#FF8A3D", "#58A6FF", "#3FCF9B"]),
    "light": dict(texto="#1F2328", suave="#59636E", neutro="#AFB8C1", cores=["#D9580B", "#0969DA", "#0B8A62"]),
}


def dados(rng):
    grupos = [((745, 120), (52, 34), 34), ((1040, 105), (46, 38), 32), ((915, 278), (62, 34), 36)]
    pontos = np.vstack([rng.normal(c, s, (n, 2)) for c, s, n in grupos])
    return np.clip(pontos, (630, 24), (1176, 350))


def kmeans(x, c):
    """Devolve centróides e rótulos de cada iteração até convergir."""
    centros, rotulos = [c], []
    while True:
        r = np.linalg.norm(x[:, None] - c[None], axis=2).argmin(1)
        novo = np.array([x[r == k].mean(0) for k in range(len(c))])
        rotulos.append(r)
        centros.append(novo)
        if np.allclose(novo, c):
            return centros, rotulos
        c = novo


def svg(tema, x, centros, rotulos):
    n = len(rotulos)
    total = PASSO * (n + 1)
    pct = lambda i: 100 * PASSO * i / total
    css, corpo = [], []

    # pontos: um keyframe por sequência de cores distinta
    seqs = {}
    for i, p in enumerate(x):
        seqs.setdefault(tuple(int(r[i]) for r in rotulos), []).append(p)
    for j, (seq, pts) in enumerate(seqs.items()):
        quadros = [f"0%,{pct(1) - 4:.1f}%{{fill:{tema['neutro']}}}"]
        for i, k in enumerate(seq, 1):
            fim = 100 if i == n else pct(i + 1) - 4
            quadros.append(f"{pct(i):.1f}%,{fim:.1f}%{{fill:{tema['cores'][k]}}}")
        css.append(f"@keyframes p{j}{{{''.join(quadros)}}}.p{j}{{fill:{tema['cores'][seq[-1]]};animation:p{j} {total:.1f}s both}}")
        corpo.append(f'<g class="p{j}">' + "".join(f'<circle cx="{a:.0f}" cy="{b:.0f}" r="6"/>' for a, b in pts) + "</g>")

    # centróides: cruzes que andam até a média do grupo
    for k, cor in enumerate(tema["cores"]):
        fx, fy = centros[-1][k]
        quadros = []
        for i in range(n + 1):
            dx, dy = centros[i][k] - centros[-1][k]
            ini, fim = (0 if i == 0 else pct(i) + 8), (100 if i == n else pct(i + 1))
            quadros.append(f"{ini:.1f}%,{fim:.1f}%{{transform:translate({dx:.0f}px,{dy:.0f}px)}}")
        css.append(f"@keyframes c{k}{{{''.join(quadros)}}}.c{k}{{animation:c{k} {total:.1f}s ease-in-out both}}")
        corpo.append(f'<g class="c{k}"><path d="M{fx - 15:.0f} {fy:.0f}h30M{fx:.0f} {fy - 15:.0f}v30" stroke="{tema["texto"]}" stroke-width="6" stroke-linecap="round"/></g>')

    fonte = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="João Assis, Ciência de Dados no Itaú Unibanco">
<style>text{{font-family:{fonte}}}{''.join(css)}@media(prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style>
<text x="0" y="180" font-size="92" font-weight="700" letter-spacing="-2.5" fill="{tema['texto']}">João Assis</text>
<text x="4" y="242" font-size="38" fill="{tema['suave']}">Ciência de Dados no Itaú</text>
{chr(10).join(corpo)}
</svg>
"""


if __name__ == "__main__":
    x = dados(np.random.default_rng(7))
    inicio = np.array([[690.0, 300.0], [800.0, 60.0], [860.0, 180.0]])
    centros, rotulos = kmeans(x, inicio)
    print(f"convergiu em {len(rotulos)} iterações")
    for nome, tema in TEMAS.items():
        Path(__file__).with_name(f"header-{nome}.svg").write_text(svg(tema, x, centros, rotulos), encoding="utf-8")
