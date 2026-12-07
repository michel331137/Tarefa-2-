# Tarefa-2-
# Contem codigo em python arquivos e fundamentos matematicos

# ============================================================
# UNIVERSIDADE FEDERAL DO RIO GRANDE DO SUL - UFRGS
# PROMEC - MEC00037
#
# Aluno: Michel dos Santos Blanco
# Professor: Bardo E. J. Bodmann
#
# TAREFA 2 - MONTE CARLO
# Distribuicao de trajetorias em esferas concentricas
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

inicio = time.perf_counter()


pasta = Path("Resultados_Tarefa_2")
pasta.mkdir(parents=True, exist_ok=True)


def salvar_grafico(nome):

    plt.tight_layout()

    plt.savefig(
        pasta / (nome + ".png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
        pasta / (nome + ".pdf"),
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


# ============================================================
# PARAMETROS DA SIMULACAO
# ============================================================

R1 = 0.5
R2 = 1.0

N = 1000000
SEED = 12345
BINS = 80

rng = np.random.default_rng(SEED)

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 12

print("=" * 60)
print("SIMULACAO MONTE CARLO")
print("=" * 60)

print("Raio interno:", R1)
print("Raio externo:", R2)
print("Numero de amostras:", N)
print("Semente:", SEED)
print("Numero de classes:", BINS)


# ============================================================
#  GERACAO UNIFORME DE PONTOS NA ESFERA
# ============================================================

def pontos_esfera(n):

    u1 = rng.random(n)
    u2 = rng.random(n)
    u3 = rng.random(n)

    r = R2 * u1**(1/3)

    theta = np.arccos(1 - 2*u2)

    phi = 2*np.pi*u3

    x = r*np.sin(theta)*np.cos(phi)
    y = r*np.sin(theta)*np.sin(phi)
    z = r*np.cos(theta)

    return np.column_stack((x, y, z))


# ============================================================
# CLASSIFICACAO DAS TRAJETORIAS
# ============================================================

def classificar(A, B):

    d = B - A

    L = np.linalg.norm(d, axis=1)

    ri = np.linalg.norm(A, axis=1)
    rf = np.linalg.norm(B, axis=1)

    interno_i = ri <= R1
    interno_f = rf <= R1

    denominador = np.sum(d*d, axis=1)

    s = np.divide(
        -np.sum(A*d, axis=1),
        denominador,
        out=np.zeros_like(L),
        where=denominador > 0
    )

    s = np.clip(s, 0, 1)

    ponto_minimo = A + s[:, None]*d

    h = np.linalg.norm(
        ponto_minimo,
        axis=1
    )

    categoria = np.full(len(L), 3)

    # Categoria 1 -> 1

    categoria[
        interno_i & interno_f
    ] = 0

    # Categoria 1 -> 2

    categoria[
        interno_i & ~interno_f
    ] = 1

    # Categoria 2 -> 1

    categoria[
        ~interno_i & interno_f
    ] = 2

    # Categoria (2 -> 2)+
    # Trajetoria atravessa a esfera interna

    categoria[
        ~interno_i
        & ~interno_f
        & (h < R1)
    ] = 4

    return L, categoria


# ============================================================
# IMULACAO DAS TRAJETORIAS INTERNAS
# ============================================================

A = pontos_esfera(N)
B = pontos_esfera(N)

L, categoria = classificar(A, B)

nomes = [
    "1 -> 1",
    "1 -> 2",
    "2 -> 1",
    "2 -> 2",
    "(2 -> 2)+"
]

cores = [
    "blue",
    "green",
    "orange",
    "red",
    "purple",
    "gray"
]

edges = np.linspace(
    0,
    2*R2,
    BINS+1
)


# ============================================================
#  PROBABILIDADES RELATIVAS
# ============================================================

print("\nPROBABILIDADES DAS TRAJETORIAS")
print("-" * 60)

quantidades = []
probabilidades_internas = []

for k in range(5):

    Nk = np.sum(categoria == k)

    Pk = Nk/N

    quantidades.append(Nk)

    probabilidades_internas.append(Pk)

    print(
        f"{nomes[k]:12s} | "
        f"Quantidade: {Nk:8d} | "
        f"Probabilidade: {100*Pk:.4f}%"
    )

media_MC = np.mean(L)

media_teorica = 36*R2/35

erro_media = abs(
    media_MC - media_teorica
)

erro_relativo = (
    erro_media/media_teorica
)*100

print("\nComprimento medio MC:", media_MC)

print(
    "Comprimento medio teorico:",
    media_teorica
)

print("Erro absoluto:", erro_media)

print(
    "Erro relativo (%):",
    erro_relativo
)

print(
    "Soma das probabilidades:",
    sum(probabilidades_internas)
)


plt.figure(figsize=(10, 6))

for k in range(5):

    plt.hist(
        L[categoria == k],
        bins=edges,
        density=True,
        histtype="step",
        linewidth=2,
        color=cores[k],
        label=nomes[k]
    )

plt.xlabel("Comprimento da trajetória L")

plt.ylabel("Densidade de probabilidade")

plt.title(
    "Distribuições de comprimento por categoria"
)

plt.legend()

plt.grid(alpha=0.3)

salvar_grafico(
    "01_Distribuicoes_por_categoria"
)

x = np.linspace(
    0,
    2*R2,
    500
)

# Distribuicao teorica para uma esfera de raio R2

p = (
    3*x**2/R2**3
    * (
        1
        - 3*x/(4*R2)
        + x**3/(16*R2**3)
    )
)

plt.figure(figsize=(10, 6))

plt.hist(
    L,
    bins=edges,
    density=True,
    alpha=0.5,
    color="steelblue",
    label="Monte Carlo"
)

plt.plot(
    x,
    p,
    color="red",
    linewidth=2.5,
    label="Solução analítica"
)

plt.axvline(
    media_MC,
    color="black",
    linestyle="--",
    label="Média Monte Carlo"
)

plt.xlabel("Comprimento da trajetória L")

plt.ylabel("Densidade de probabilidade")

plt.title(
    "Validação analítica da distribuição total"
)

plt.legend()

plt.grid(alpha=0.3)

salvar_grafico(
    "02_Validacao_analitica"
)


plt.figure(figsize=(10, 6))

valores = (
    100*np.array(probabilidades_internas)
)

barras = plt.bar(
    nomes,
    valores,
    color=cores[:5],
    edgecolor="black",
    alpha=0.8
)

for barra, valor in zip(barras, valores):

    plt.text(
        barra.get_x() + barra.get_width()/2,
        barra.get_height() + 0.5,
        f"{valor:.2f}%",
        ha="center"
    )

plt.xlabel("Categoria da trajetória")

plt.ylabel("Probabilidade (%)")

plt.title(
    "Probabilidades relativas das trajetórias"
)

plt.ylim(0, max(valores)*1.15)

plt.grid(axis="y", alpha=0.3)

salvar_grafico(
    "03_Probabilidades_relativas"
)


# ============================================================
#  MODELO FISICO COM ESCAPE
# ============================================================

A = pontos_esfera(N)

# Geracao de direcoes isotropicas

mu = 2*rng.random(N) - 1

phi = 2*np.pi*rng.random(N)

v = np.column_stack((

    np.sqrt(1-mu**2)*np.cos(phi),

    np.sqrt(1-mu**2)*np.sin(phi),

    mu

))

g = np.sum(A*v, axis=1)

# Distancia ate a fronteira externa

D = -g + np.sqrt(
    np.maximum(
        g**2 + R2**2
        - np.sum(A*A, axis=1),
        0
    )
)

# Coeficiente de interacao adotado

Sigma = 1.0

# Livre caminho aleatorio

S = (
    -np.log1p(-rng.random(N))
    / Sigma
)

# Condicao de escape

escape = S >= D

# Comprimento efetivamente percorrido

T = np.minimum(S, D)

B = A + T[:, None]*v

_, cat_escape = classificar(A, B)

# Categoria adicional de escape

cat_escape[escape] = 5

nomes_escape = nomes + ["Escape"]

P_escape = np.mean(escape)

N_escape = np.sum(escape)

print("\nMODELO FISICO COM ESCAPE")
print("-" * 60)

print("Coeficiente Sigma:", Sigma)

print(
    "Quantidade de escapes:",
    N_escape
)

print(
    "Probabilidade de escape:",
    100*P_escape,
    "%"
)

print(
    "Probabilidade de interação interna:",
    100*(1-P_escape),
    "%"
)




plt.figure(figsize=(10, 6))

plt.hist(
    T[escape],
    bins=edges,
    density=True,
    color="orange",
    edgecolor="black",
    alpha=0.7
)

plt.axvline(
    np.mean(T[escape]),
    color="red",
    linestyle="--",
    linewidth=2,
    label="Comprimento médio de escape"
)

plt.xlabel("Comprimento da trajetória L")

plt.ylabel("Densidade de probabilidade")

plt.title(
    "Distribuição dos comprimentos de escape"
)

plt.legend()

plt.grid(alpha=0.3)

salvar_grafico(
    "04_Distribuicao_escape"
)


# ============================================================
#  DISTRIBUICOES DO MODELO COM ESCAPE
# ============================================================

H = np.array([

    np.histogram(
        T[cat_escape == k],
        bins=edges
    )[0]

    for k in range(6)

])

probabilidades_escape = []

quantidades_escape = []

print("\nCATEGORIAS COM ESCAPE")
print("-" * 60)

for k in range(6):

    Nk = np.sum(cat_escape == k)

    Pk = Nk/N

    quantidades_escape.append(Nk)

    probabilidades_escape.append(Pk)

    print(
        f"{nomes_escape[k]:12s} | "
        f"Quantidade: {Nk:8d} | "
        f"Probabilidade: {100*Pk:.4f}%"
    )


plt.figure(figsize=(10, 6))

for k in range(6):

    dados = T[cat_escape == k]

    if len(dados) > 0:

        plt.hist(
            dados,
            bins=edges,
            density=True,
            histtype="step",
            linewidth=2,
            color=cores[k],
            label=nomes_escape[k]
        )

plt.xlabel("Comprimento da trajetória L")

plt.ylabel("Densidade de probabilidade")

plt.title(
    "Distribuições condicionais com escape"
)

plt.legend()

plt.grid(alpha=0.3)

salvar_grafico(
    "05_Distribuicoes_com_escape"
)


M = 1000

probabilidades = H.ravel()/H.sum()

indices = rng.choice(

    6*BINS,

    size=M,

    p=probabilidades

)

categorias_reduzidas = indices//BINS

classes = indices % BINS

delta = edges[1] - edges[0]

L_reduzido = (

    edges[classes]

    + delta*rng.random(M)

)

print("\nSIMULACAO REDUZIDA")
print("-" * 60)

quantidades_reduzidas = []

probabilidades_reduzidas = []

for k in range(6):

    Nk = np.sum(
        categorias_reduzidas == k
    )

    Pk = Nk/M

    quantidades_reduzidas.append(Nk)

    probabilidades_reduzidas.append(Pk)

    print(
        f"{nomes_escape[k]:12s} | "
        f"Quantidade: {Nk:5d} | "
        f"Probabilidade: {100*Pk:.4f}%"
    )

media_original = np.mean(T)

media_reduzida = np.mean(L_reduzido)

print(
    "\nMedia original com escape:",
    media_original
)

print(
    "Media reduzida:",
    media_reduzida
)

print(
    "Diferenca entre as medias:",
    abs(media_original-media_reduzida)
)



plt.figure(figsize=(10, 6))

plt.hist(
    T,
    bins=edges,
    density=True,
    histtype="step",
    linewidth=2.5,
    color="blue",
    label=f"Monte Carlo - N = {N:,}"
)

plt.hist(
    L_reduzido,
    bins=edges,
    density=True,
    alpha=0.5,
    color="orange",
    edgecolor="black",
    label=f"Simulação reduzida - N = {M:,}"
)

plt.xlabel("Comprimento da trajetória L")

plt.ylabel("Densidade de probabilidade")

plt.title(
    "Comparação da simulação original e reduzida"
)

plt.legend()

plt.grid(alpha=0.3)

salvar_grafico(
    "06_Comparacao_simulacoes"
)


plt.figure(figsize=(11, 6))

posicoes = np.arange(6)

largura = 0.35

plt.bar(

    posicoes - largura/2,

    100*np.array(probabilidades_escape),

    largura,

    color="steelblue",

    label="Simulação original"

)

plt.bar(

    posicoes + largura/2,

    100*np.array(probabilidades_reduzidas),

    largura,

    color="orange",

    label="Simulação reduzida"

)

plt.xticks(
    posicoes,
    nomes_escape
)

plt.xlabel("Categoria da trajetória")

plt.ylabel("Probabilidade (%)")

plt.title(
    "Comparação das probabilidades por categoria"
)

plt.legend()

plt.grid(axis="y", alpha=0.3)

salvar_grafico(
    "07_Comparacao_probabilidades"
)


with open(

    pasta / "Resultados_probabilidades.csv",

    "w",

    encoding="utf-8-sig"

) as arquivo:

    arquivo.write(

        "Categoria;"
        "Quantidade_original;"
        "Probabilidade_original_percentual;"
        "Quantidade_reduzida;"
        "Probabilidade_reduzida_percentual\n"

    )

    for k in range(6):

        linha = (

            f"{nomes_escape[k]};"

            f"{quantidades_escape[k]};"

            f"{100*probabilidades_escape[k]:.6f};"

            f"{quantidades_reduzidas[k]};"

            f"{100*probabilidades_reduzidas[k]:.6f}\n"

        )

        arquivo.write(
            linha.replace(".", ",")
        )


# Exportacao das probabilidades sem escape

with open(

    pasta / "Probabilidades_internas.csv",

    "w",

    encoding="utf-8-sig"

) as arquivo:

    arquivo.write(

        "Categoria;"
        "Quantidade;"
        "Probabilidade_percentual\n"

    )

    for k in range(5):

        linha = (

            f"{nomes[k]};"

            f"{quantidades[k]};"

            f"{100*probabilidades_internas[k]:.6f}\n"

        )

        arquivo.write(
            linha.replace(".", ",")
        )


centros = (
    edges[:-1] + edges[1:]
)/2

densidade_total = np.histogram(

    L,

    bins=edges,

    density=True

)[0]

densidade_teorica = (

    3*centros**2/R2**3

    * (

        1

        - 3*centros/(4*R2)

        + centros**3/(16*R2**3)

    )

)

dados_pdf = np.column_stack((

    centros,

    densidade_total,

    densidade_teorica

))

np.savetxt(

    pasta / "Distribuicao_total.csv",

    dados_pdf,

    delimiter=";",

    fmt="%.8f",

    header="Comprimento;Monte_Carlo;Analitica",

    comments=""

)


tempo_total = time.perf_counter() - inicio

with open(

    pasta / "Resumo_simulacao.txt",

    "w",

    encoding="utf-8"

) as arquivo:

    arquivo.write(
        "TAREFA 2 - MONTE CARLO\n"
    )

    arquivo.write(
        "Aluno: Michel dos Santos Blanco\n"
    )

    arquivo.write(
        "Professor: Bardo E. J. Bodmann\n\n"
    )

    arquivo.write(
        f"Raio interno: {R1}\n"
    )

    arquivo.write(
        f"Raio externo: {R2}\n"
    )

    arquivo.write(
        f"Numero de amostras: {N}\n"
    )

    arquivo.write(
        f"Semente: {SEED}\n"
    )

    arquivo.write(
        f"Comprimento medio MC: {media_MC:.8f}\n"
    )

    arquivo.write(
        f"Media teorica: {media_teorica:.8f}\n"
    )

    arquivo.write(
        f"Erro relativo: {erro_relativo:.6f}%\n"
    )

    arquivo.write(
        f"Probabilidade de escape: {100*P_escape:.6f}%\n"
    )

    arquivo.write(
        f"Media original com escape: {media_original:.8f}\n"
    )

    arquivo.write(
        f"Media reduzida: {media_reduzida:.8f}\n"
    )

    arquivo.write(
        f"Tempo de execucao: {tempo_total:.2f} s\n"
    )


print("\n" + "="*60)

print("SIMULACAO CONCLUIDA")

print("="*60)

print(
    f"Tempo de execucao: {tempo_total:.2f} segundos"
)

print("\nArquivos salvos em:")

print(pasta.resolve())

print("\nARQUIVOS GERADOS:")

for arquivo in sorted(pasta.iterdir()):

    print(arquivo.name)

print("\nFIM DO PROGRAMA")
