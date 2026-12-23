"""Gera o cabeçalho animado do README: uma rede neural aprendendo a separar duas classes.

A rede é treinada aqui, em NumPy puro, e a animação mostra a fronteira de decisão
ao longo do treino.

Uso: pip install numpy contourpy && python assets/gerar_header.py
"""
from pathlib import Path

import numpy as np
from contourpy import contour_generator

W, H = 1200, 380
CAIXA = (600, 1200, 0, 380)  # área do gráfico no SVG: x0, x1, y0, y1
DOMINIO = (-2.05, 3.05, -1.42, 1.92)  # mesma área nas coordenadas dos dados
NIVEIS = (0.1, 0.3, 0.5, 0.7, 0.9)
QUADROS, PONTOS = 22, 64
CICLO, TREINO, PAUSA = 11.0, 0.62, 0.86  # segundos; frações do ciclo
TEMAS = {
    "dark": dict(texto="#F0F3F6", suave="#9BA5B1", a="#FF8A3D", b="#58A6FF", fundo=0.13),
    "light": dict(texto="#1F2328", suave="#59636E", a="#D9580B", b="#0969DA", fundo=0.09),
}


def duas_luas(rng, n=62, ruido=0.13):
    t = rng.uniform(0, np.pi, n)
    cima = np.c_[np.cos(t), np.sin(t)]
    baixo = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    return np.vstack([cima, baixo]) + rng.normal(0, ruido, (2 * n, 2)), np.r_[np.zeros(n), np.ones(n)]


class Rede:
    """MLP 2-16-16-1 com tanh, treinada com Adam."""

    def __init__(self, rng, dims=(2, 16, 16, 1)):
        self.p = [m for a, b in zip(dims, dims[1:]) for m in (rng.normal(0, a**-0.5, (a, b)), np.zeros(b))]
        self.m = [np.zeros_like(p) for p in self.p]
        self.v = [np.zeros_like(p) for p in self.p]
        self.t = 0

    def frente(self, x):
        ativ = [x]
        for i in range(0, len(self.p), 2):
            z = ativ[-1] @ self.p[i] + self.p[i + 1]
            ativ.append(np.tanh(z) if i < len(self.p) - 2 else 1 / (1 + np.exp(-z)))
        return ativ

    def passo(self, x, y, lr=0.004, l2=1e-3):
        ativ = self.frente(x)
        delta, grads = (ativ[-1] - y[:, None]) / len(x), []
        for i in range(len(self.p) - 2, -1, -2):
            camada = i // 2
            grads[:0] = [ativ[camada].T @ delta + l2 * self.p[i], delta.sum(0)]
            delta = (delta @ self.p[i].T) * (1 - ativ[camada] ** 2)
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= lr * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def para_svg(p):
    (x0, x1, y0, y1), (a0, a1, b0, b1) = CAIXA, DOMINIO
    return np.c_[x0 + (p[:, 0] - a0) / (a1 - a0) * (x1 - x0), y1 - (p[:, 1] - b0) / (b1 - b0) * (y1 - y0)]


def curva(rede, nivel, margem=0.6):
    """Maior curva de nível, reamostrada para ter sempre o mesmo número de pontos."""
    a0, a1, b0, b1 = DOMINIO
    xs, ys = np.linspace(a0, a1, 180), np.linspace(b0 - margem, b1 + margem, 180)
    grade = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    z = rede.frente(grade)[-1].reshape(180, 180)
    linhas = contour_generator(xs, ys, z).lines(nivel)
    if not linhas:
        return None
    comp = lambda l: np.linalg.norm(np.diff(l, axis=0), axis=1)
    l = max(linhas, key=lambda l: comp(l).sum())
    l = l if l[0, 0] < l[-1, 0] else l[::-1]
    s = np.r_[0, comp(l).cumsum()]
    u = np.linspace(0, s[-1], PONTOS)
    return para_svg(np.c_[np.interp(u, s, l[:, 0]), np.interp(u, s, l[:, 1])])


def d(pts):
    return "M" + "L".join(f"{x:.0f} {y:.0f}" for x, y in pts)


def treinar(x, y, rng, epocas=1500):
    rede = Rede(rng)
    marcos = set(np.unique(np.geomspace(12, epocas, QUADROS * 2).astype(int)))
    quadros = []
    for e in range(1, epocas + 1):
        rede.passo(x, y)
        if e in marcos:
            c = [curva(rede, n) for n in NIVEIS]
            if all(k is not None for k in c):
                quadros.append((e, c, (rede.frente(x)[-1][:, 0] > 0.5) == y))
    escolha = np.linspace(0, len(quadros) - 1, QUADROS).astype(int)
    return [quadros[i] for i in escolha]


def svg(t, x, y, quadros):
    n = len(quadros)
    tempos = [*np.linspace(0.04, TREINO, n), PAUSA, 1]
    chaves = ";".join(f"{k:.3f}" for k in [0, *tempos])
    ordem = [0, *range(n), n - 1, 0]

    def caminho(formas, extra):
        vals = ";".join(formas[i] for i in ordem)
        return (f'<path d="{formas[-1]}" {extra}><animate class="mov" attributeName="d" dur="{CICLO}s" '
                f'repeatCount="indefinite" keyTimes="{chaves}" values="{vals}"/></path>')

    def desenho(animado):
        tira = (lambda s: s) if animado else (lambda s: s.split("><animate")[0] + "/>")
        meio = NIVEIS.index(0.5)
        out = []
        for cor, canto in ((t["a"], -200), (t["b"], H + 200)):
            formas = [d(c[meio]) + f"L1300 {c[meio][-1, 1]:.0f}L1300 {canto}L500 {canto}L500 {c[meio][0, 1]:.0f}Z" for _, c, _ in quadros]
            out.append(tira(caminho(formas, f'fill="{cor}" fill-opacity="{t["fundo"]}"')))
        for i, nivel in enumerate(NIVEIS):
            formas = [d(c[i]) for _, c, _ in quadros]
            cor = t["texto"] if i == meio else t["a"] if nivel < 0.5 else t["b"]
            estilo = 'stroke-width="4"' if i == meio else 'stroke-width="2" stroke-opacity=".5"'
            out.append(tira(caminho(formas, f'fill="none" stroke="{cor}" stroke-linejoin="round" {estilo}')))
        # ponto vazado = a rede ainda erra; cheio = acerta
        for (px, py), classe, certos in zip(para_svg(x), y, zip(*(q[2] for q in quadros))):
            cor = t["b"] if classe else t["a"]
            base = f'<circle cx="{px:.0f}" cy="{py:.0f}" r="6" fill="{cor}" stroke="{cor}" stroke-width="2.5" fill-opacity="{int(certos[-1])}"'
            if animado and not all(certos):
                vals = ";".join(str(int(certos[i])) for i in ordem)
                out.append(f'{base}><animate attributeName="fill-opacity" dur="{CICLO}s" repeatCount="indefinite" keyTimes="{chaves}" values="{vals}"/></circle>')
            else:
                out.append(base + "/>")
        return "\n".join(out)

    fonte = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="João Assis, Ciência de Dados no Itaú Unibanco">
<style>text{{font-family:{fonte}}}.fixo{{display:none}}@media(prefers-reduced-motion:reduce){{.anima{{display:none}}.fixo{{display:inline}}}}</style>
<defs>
<linearGradient id="h"><stop offset="0" stop-color="#000"/><stop offset=".3" stop-color="#fff"/><stop offset=".78" stop-color="#fff"/><stop offset="1" stop-color="#000"/></linearGradient>
<linearGradient id="v" x2="0" y2="1"><stop offset="0" stop-color="#000"/><stop offset=".24" stop-color="#000" stop-opacity="0"/><stop offset=".76" stop-color="#000" stop-opacity="0"/><stop offset="1" stop-color="#000"/></linearGradient>
<mask id="borda" maskUnits="userSpaceOnUse" x="600" y="0" width="600" height="{H}"><rect x="600" width="600" height="{H}" fill="url(#h)"/><rect x="600" width="600" height="{H}" fill="url(#v)"/></mask>
</defs>
<text x="0" y="180" font-size="92" font-weight="700" letter-spacing="-2.5" fill="{t['texto']}">João Assis</text>
<text x="4" y="242" font-size="38" fill="{t['suave']}">Ciência de Dados no Itaú</text>
<g mask="url(#borda)">
<g class="anima">
{desenho(True)}
</g>
<g class="fixo">
{desenho(False)}
</g>
</g>
</svg>
"""


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    x, y = duas_luas(rng)
    quadros = treinar(x, y, rng)
    for e, _, ok in quadros:
        print(f"época {e:4d}: {ok.mean():.0%} de acerto")
    for nome, tema in TEMAS.items():
        Path(__file__).with_name(f"header-{nome}.svg").write_text(svg(tema, x, y, quadros), encoding="utf-8")
