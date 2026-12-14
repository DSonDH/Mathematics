행렬(matrix), 순열·조합(permutation and combination), 행렬식(determinant), 그래프(graph)는 서로 독립적인 수학적 개념처럼 보이지만, 실제로는 매우 긴밀하게 연결되어 있다. 특히 **대수적 그래프 이론(Algebraic Graph Theory), 조합행렬론(Combinatorial Matrix Theory), 스펙트럴 그래프 이론(Spectral Graph Theory)**에서는 이들의 관계 자체가 핵심 연구 대상이다.

본질적으로 다음과 같은 관계가 성립한다.

- **그래프**: 객체들 사이의 관계를 구조적으로 표현한다.
- **행렬**: 객체들 사이의 관계를 대수적으로 표현한다.
- **순열·조합**: 가능한 관계의 배치, 선택 및 연결 구조를 표현한다.
- **행렬식, 대각합, 고윳값, 계수(rank)**: 관계 구조의 특정 성질을 대수적 수치로 요약한다.

엄밀하게 말하면 행렬식은 행렬에 대한 함수(matrix function)이며, 행렬이 표본으로부터 구성된 경우에는 통계량(statistic)이 될 수 있다.

# 1. 전체적인 관계

| 행렬 및 대수적 개념 | 조합론적 해석 | 그래프 이론적 해석 |
|---|---|---|
| 행렬 원소 $a_{ij}$ | 두 원소 사이의 대응 | 간선의 존재 및 가중치 |
| 행렬 곱 $AB$ | 중간 원소를 경유하는 대응의 합 | 보행(walk)의 합성 |
| 행렬 거듭제곱 $A^k$ | 연속적인 선택과 배치 | 길이 $k$인 보행 |
| 순열 $\sigma$ | 일대일 대응 | 서로소 방향 순환들의 집합 |
| 순열행렬 $P$ | 원소의 재배치 | 정점의 재명명 |
| 행렬식 $\det(A)$ | 부호를 고려한 순열별 곱의 합 | 부호 있는 순환 덮개의 가중합 |
| 퍼머넌트 $\text{perm}(A)$ | 부호를 제외한 순열별 곱의 합 | 완전 매칭 및 순환 덮개 |
| 대각합 $\text{tr}(A^k)$ | 시작점과 끝점이 같은 선택의 합 | 닫힌 보행의 개수 또는 가중합 |
| 고윳값 $\lambda_i$ | 행렬 구조의 대수적 특성 | 연결성, 확산, 안정성 등 |
| 라플라시안 행렬 $L$ | 간선 관계의 집계 | 연결성, 분할, 신장 트리 |
| 소행렬식(minor) | 부분집합 선택과 순열 | 부분 그래프 및 매칭 구조 |

# 2. 행렬과 그래프의 관계

## 2.1 인접행렬(Adjacency matrix)

정점 집합과 간선 집합으로 구성된 방향 그래프를 생각하자.

$$
G=(V,E),\qquad V=\{1,2,\ldots,n\}
$$

그래프의 인접행렬을 다음과 같이 정의한다.

$$
A=(a_{ij})\in\mathbb R^{n\times n}
$$

$$
a_{ij}=
\begin{cases}
1,&(i,j)\in E,\\
0,&(i,j)\notin E.
\end{cases}
$$

예를 들어 다음과 같은 방향 그래프가 존재한다고 하자.

$$
1\xrightarrow{}2\xrightarrow{}3\xrightarrow{}1
$$

이에 대응하는 인접행렬은 다음과 같다.

$$
A=
\begin{pmatrix}
0&1&0\\
0&0&1\\
1&0&0
\end{pmatrix}.
$$

이때 그래프와 행렬은 동일한 관계 정보를 서로 다른 형식으로 표현한 것이다.

가중 방향 그래프로 일반화하면

$$
a_{ij}=w_{ij}
$$

로 정의할 수 있다. 이때 $w_{ij}$는 영향력, 거리, 전파계수, 전이확률 등을 나타낼 수 있다.

## 2.2 행렬 곱셈의 그래프 이론적 의미

행렬 곱셈의 정의는 다음과 같다.

$$
(A^2)_{ij}=\sum_{k=1}^{n}a_{ik}a_{kj}.
$$

여기서 각각의 곱

$$
a_{ik}a_{kj}
$$

은 그래프에서 다음과 같은 연결에 대응한다.

$$
i\longrightarrow k\longrightarrow j
$$

따라서 0-1 인접행렬에 대해

$$
\boxed{
(A^2)_{ij}
=
i\text{에서 }j\text{로 가는 길이 2의 보행 개수}
}
$$

가 성립한다.

이를 일반화하면

$$
(A^m)_{ij}
=
\sum_{k_1,\ldots,k_{m-1}}
a_{ik_1}a_{k_1k_2}\cdots a_{k_{m-1}j}
$$

이므로 다음 정리가 성립한다.

**정리.** 그래프 $G$의 인접행렬을 $A$라 하면, $(A^m)_{ij}$는 정점 $i$에서 $j$로 가는 길이 $m$인 보행의 개수이다.

앞의 예제에서는

$$
A^2=
\begin{pmatrix}
0&0&1\\
1&0&0\\
0&1&0
\end{pmatrix},
\qquad
A^3=
\begin{pmatrix}
1&0&0\\
0&1&0\\
0&0&1
\end{pmatrix}
=I.
$$

세 번 이동하면 반드시 원래 정점으로 돌아온다는 그래프의 구조가 행렬 연산으로 표현된 것이다.

단, 보행(walk)은 정점이나 간선의 반복을 허용하므로 경로(path)와 구분해야 한다.

# 3. 순열과 행렬, 그래프의 관계

## 3.1 순열은 특별한 형태의 그래프이다

순열은 전단사 함수이다.

$$
\sigma:\{1,\ldots,n\}\to\{1,\ldots,n\}.
$$

예를 들어

$$
\sigma=
\begin{pmatrix}
1&2&3&4&5\\
2&3&1&5&4
\end{pmatrix}
$$

를 생각하자.

이를 순환 표기법(cycle notation)으로 나타내면

$$
\sigma=(1\ 2\ 3)(4\ 5)
$$

이다.

그래프로 표현하면

$$
1\longrightarrow2\longrightarrow3\longrightarrow1
$$

$$
4\rightleftarrows5
$$

가 된다.

모든 순열은 서로소인 순환(disjoint cycles)들로 유일하게 분해할 수 있다. 따라서 순열은 다음 조건을 만족하는 방향 그래프와 일대일로 대응한다.

$$
\deg^+(v)=\deg^-(v)=1
\qquad \forall v\in V.
$$

즉, 모든 정점의 진입차수와 진출차수가 정확히 1인 그래프이다. 고정점은 자기 자신으로 연결되는 루프에 대응한다.

## 3.2 순열행렬(Permutation matrix)

위 순열에 대응하는 행렬을

$$
P_\sigma=
\begin{pmatrix}
0&1&0&0&0\\
0&0&1&0&0\\
1&0&0&0&0\\
0&0&0&0&1\\
0&0&0&1&0
\end{pmatrix}
$$

로 정의할 수 있다.

일반적으로

$$
(P_\sigma)_{ij}
=
\begin{cases}
1,&j=\sigma(i),\\
0,&\text{otherwise}.
\end{cases}
$$

순열행렬은 각 행과 각 열에 정확히 하나의 1을 가진다.

따라서 다음 세 대상은 동일한 정보를 표현한다.

$$
\boxed{
\text{순열}
\longleftrightarrow
\text{순열행렬}
\longleftrightarrow
\text{서로소 방향 순환들의 집합}
}
$$

## 3.3 순열의 부호와 그래프의 관계

순열 $\sigma$를 서로소인 $c(\sigma)$개의 순환으로 분해하면

$$
\boxed{
\text{sgn}(\sigma)=(-1)^{n-c(\sigma)}
}
$$

가 성립한다. 여기서 고정점도 길이 1의 순환으로 계산한다.

**증명.**

길이가 $k$인 순환은 $k-1$개의 전치로 분해할 수 있다.

$$
(i_1\ i_2\ \cdots\ i_k)
=
(i_1\ i_k)\cdots(i_1\ i_3)(i_1\ i_2).
$$

따라서 순환의 부호는

$$
(-1)^{k-1}
$$

이다.

각 순환의 길이를 $k_1,\ldots,k_c$라 하면

$$
\sum_{r=1}^{c}k_r=n
$$

이므로

$$
\begin{aligned}
\text{sgn}(\sigma)
&=\prod_{r=1}^{c}(-1)^{k_r-1}\\
&=(-1)^{\sum_{r=1}^{c}(k_r-1)}\\
&=(-1)^{n-c}.
\end{aligned}
$$

$\square$

앞서 선형대수학에서 다루었던 순열의 부호가 그래프의 순환 구조와 직접 연결되는 지점이다.

# 4. 행렬식과 그래프의 관계

이 부분이 네 가지 개념의 관계에서 가장 핵심적이다.

## 4.1 행렬식의 조합론적 정의

행렬식의 Leibniz 공식은 다음과 같다.

$$
\boxed{
\det(A)=
\sum_{\sigma\in S_n}
\text{sgn}(\sigma)
\prod_{i=1}^{n}a_{i,\sigma(i)}
}
$$

여기서 $S_n$은 $n$개 원소에 대한 모든 순열의 집합이며,

$$
|S_n|=n!
$$

이다.

즉, 행렬식은 행렬에서 각 행과 각 열마다 정확히 하나의 원소를 선택하는 모든 경우를 고려하고, 선택된 원소들의 곱에 순열의 부호를 부여하여 합산한 것이다.

## 4.2 행렬식의 그래프 이론적 해석

행렬 $A$를 가중 방향 그래프의 인접행렬이라고 생각하자.

순열 $\sigma$에 대응하는 항

$$
\prod_{i=1}^{n}a_{i,\sigma(i)}
$$

은 다음 간선들을 선택한 것과 같다.

$$
1\to\sigma(1),\quad
2\to\sigma(2),\quad
\ldots,\quad
n\to\sigma(n).
$$

순열은 전단사이므로 모든 정점에서 정확히 하나의 간선이 나가고, 정확히 하나의 간선이 들어온다.

따라서 선택된 간선들은 그래프의 모든 정점을 포함하는 서로소 순환들을 구성한다.

이를 **순환 덮개(cycle cover)**라고 한다.

그래프 $G$의 모든 순환 덮개의 집합을 $\mathcal C(G)$라 하고, $c(C)$를 순환 덮개 $C$에 포함된 순환의 개수라 하면

$$
\boxed{
\det(A)=
\sum_{C\in\mathcal C(G)}
(-1)^{n-c(C)}
\prod_{(i,j)\in C}a_{ij}
}
$$

가 성립한다.

즉, **행렬식은 그래프 전체를 덮는 가능한 순환 구조들을 부호와 가중치를 고려하여 합산한 값**이다.

## 4.3 구체적인 예제

다음 행렬을 생각하자.

$$
A=
\begin{pmatrix}
0&a&b\\
c&0&d\\
e&f&0
\end{pmatrix}.
$$

행렬식을 전개하면

$$
\det(A)=ade+bcf
$$

이다.

각 항은 다음과 같은 그래프 구조에 대응한다.

| 순열 | 순환 구조 | 가중치 |
|---|---|---|
| $(1\ 2\ 3)$ | $1\to2\to3\to1$ | $ade$ |
| $(1\ 3\ 2)$ | $1\to3\to2\to1$ | $bcf$ |

두 순환 모두 길이가 3이므로

$$
\text{sgn}(\sigma)=(-1)^{3-1}=1
$$

이다.

나머지 순열들은 적어도 하나의 고정점을 포함하는데, 대각원소가 모두 0이므로 해당 항들은 사라진다.

이것이 행렬식의 전개에서 특정 항만 살아남는 이유에 대한 그래프 이론적 해석이다.

# 5. 행렬식과 퍼머넌트(Permanent)

행렬식과 거의 동일하지만 순열의 부호를 제거한 함수가 존재한다.

$$
\boxed{
\text{perm}(A)
=
\sum_{\sigma\in S_n}
\prod_{i=1}^{n}a_{i,\sigma(i)}
}
$$

이를 퍼머넌트라고 한다.

두 함수를 비교하면 다음과 같다.

$$
\begin{aligned}
\det(A)
&=\sum_{\sigma\in S_n}
\text{sgn}(\sigma)
\prod_i a_{i,\sigma(i)},\\
\text{perm}(A)
&=\sum_{\sigma\in S_n}
\prod_i a_{i,\sigma(i)}.
\end{aligned}
$$

## 5.1 완전 매칭(Perfect matching)과의 관계

행렬의 행과 열을 각각 별개의 정점 집합으로 생각하자.

$$
U=\{u_1,\ldots,u_n\},
\qquad
V=\{v_1,\ldots,v_n\}.
$$

그리고 $a_{ij}=1$일 때 $u_i$와 $v_j$를 연결하면 이분 그래프(bipartite graph)가 구성된다.

이때 모든 정점을 중복 없이 일대일로 연결하는 것을 완전 매칭이라고 한다.

0-1 행렬에 대해서는

$$
\boxed{
\text{perm}(A)
=
\text{이분 그래프의 완전 매칭 개수}
}
$$

가 성립한다.

예를 들어

$$
A=
\begin{pmatrix}
1&1\\
1&1
\end{pmatrix}
$$

이면 가능한 완전 매칭은 두 가지이다.

$$
\text{perm}(A)=1+1=2
$$

그러나

$$
\det(A)=1-1=0
$$

이다.

따라서 행렬식이 0이라는 사실이 그래프에 완전 매칭이나 순환 덮개가 존재하지 않는다는 의미는 아니다. 서로 다른 구조들의 기여가 부호에 의해 상쇄될 수도 있다.

## 5.2 계산복잡도와의 관계

흥미로운 점은 두 함수의 정의가 거의 동일하지만 계산복잡도는 크게 다르다는 것이다.

| 구분 | Determinant | Permanent |
|---|---|---|
| 순열 고려 | $n!$개 | $n!$개 |
| 순열 부호 | 사용 | 사용하지 않음 |
| 직접 전개 | $O(n\cdot n!)$ | $O(n\cdot n!)$ |
| 효율적인 일반 계산 | 가우스 소거법 $O(n^3)$ 산술연산 | 일반적인 다항시간 정확 계산 알고리즘이 알려져 있지 않음 |
| 계산복잡도 | 다항시간 계산 가능 | 0-1 행렬에서도 $\#P$-complete |
| 그래프 해석 | 부호 있는 구조의 합 | 구조의 개수 또는 가중합 |

순열의 부호 하나가 대수적 성질과 계산복잡도에 근본적인 차이를 발생시킨다.

# 6. 대각합, 고윳값과 그래프의 관계

## 6.1 대각합(Trace)

대각합은 다음과 같이 정의된다.

$$
\text{tr}(A)=\sum_{i=1}^n a_{ii}.
$$

앞서 행렬의 거듭제곱이 보행을 나타낸다는 사실을 이용하면,

$$
\text{tr}(A^k)
=\sum_{i=1}^{n}(A^k)_{ii}
$$

이므로 다음 관계가 성립한다.

$$
\boxed{
\text{tr}(A^k)
=
\text{길이 }k\text{인 닫힌 보행의 개수}
}
$$

단, 0-1 인접행렬을 기준으로 하며 시작점이 다른 보행은 별도로 계산한다.

특히 자기 루프가 없는 단순 무방향 그래프에서는 다음과 같은 결과를 얻는다.

| 그래프의 구조 | 행렬을 이용한 계산 |
|---|---|
| 간선 개수 | $\displaystyle \frac{\text{tr}(A^2)}{2}$ |
| 삼각형 개수 | $\displaystyle \frac{\text{tr}(A^3)}{6}$ |
| 길이 $k$인 닫힌 보행 개수 | $\text{tr}(A^k)$ |
| 정점 $i$의 차수 | $(A^2)_{ii}$ |

예를 들어 삼각형 그래프의 인접행렬은

$$
A=
\begin{pmatrix}
0&1&1\\
1&0&1\\
1&1&0
\end{pmatrix}
$$

이고,

$$
A^3=
\begin{pmatrix}
2&3&3\\
3&2&3\\
3&3&2
\end{pmatrix}
$$

이므로 삼각형의 개수는

$$
\frac{\text{tr}(A^3)}{6}
=\frac{6}{6}=1
$$

이다.

6으로 나누는 이유는 하나의 삼각형에 대해 시작점이 3가지이고 순회 방향이 2가지이기 때문이다.

이처럼 그래프의 부분 구조를 행렬 연산으로 계산할 수 있다. [SUNY Geneseo](https://www.geneseo.edu/~aguilar/public/assets/courses/310/algebraic-graph-theory.pdf?utm_source=chatgpt.com#page=54)

## 6.2 고윳값(Eigenvalue)

행렬 $A$의 고윳값을 중복도를 포함하여

$$
\lambda_1,\ldots,\lambda_n
$$

이라 하면 다음이 성립한다.

$$
\det(A)=\prod_{i=1}^{n}\lambda_i
$$

$$
\text{tr}(A)=\sum_{i=1}^{n}\lambda_i
$$

$$
\text{tr}(A^k)=\sum_{i=1}^{n}\lambda_i^k.
$$

따라서 그래프의 닫힌 보행 개수는 고윳값만으로 계산할 수 있다.

$$
\boxed{
\text{길이 }k\text{인 닫힌 보행 개수}
=\sum_{i=1}^{n}\lambda_i^k
}
$$

특히 단순 무방향 그래프에서는

$$
|E|=\frac12\sum_{i=1}^{n}\lambda_i^2
$$

이고, 삼각형의 개수는

$$
N_{\triangle}=\frac16\sum_{i=1}^{n}\lambda_i^3
$$

이다.

이러한 관계를 체계적으로 연구하는 분야가 **스펙트럴 그래프 이론(Spectral Graph Theory)**이다.

다만 고윳값이 동일하다고 해서 그래프 구조까지 동일한 것은 아니다. 서로 동형이 아니면서 동일한 고윳값 집합을 가지는 그래프(cospectral graphs)가 존재한다.

# 7. 조합과 행렬식: 부분집합 선택

순열뿐 아니라 조합 역시 행렬식에 깊게 관여한다.

## 7.1 특성다항식과 주 소행렬식

행렬 $A\in\mathbb R^{n\times n}$의 특성다항식을 생각하자.

$$
p_A(t)=\det(tI-A).
$$

이를 전개하면

$$
p_A(t)
=t^n-e_1(A)t^{n-1}
+e_2(A)t^{n-2}
-\cdots+(-1)^ne_n(A)
$$

이다.

여기서

$$
\boxed{
e_k(A)=
\sum_{\substack{S\subseteq\{1,\ldots,n\}\\|S|=k}}
\det(A_{S,S})
}
$$

이다.

$A_{S,S}$는 동일한 인덱스 집합 $S$에 해당하는 행과 열을 선택한 주 부분행렬(principal submatrix)이다.

가능한 선택의 개수는

$$
\binom nk
$$

이다.

그런데 고윳값을 이용해 특성다항식을 전개하면

$$
p_A(t)=\prod_{i=1}^{n}(t-\lambda_i)
$$

이므로 다음 항등식을 얻는다.

$$
\boxed{
\sum_{1\leq i_1<\cdots<i_k\leq n}
\lambda_{i_1}\cdots\lambda_{i_k}
=
\sum_{|S|=k}\det(A_{S,S})
}
$$

이는 다음 네 개념을 동시에 연결한다.

- 조합: $n$개 중 $k$개를 선택한다.
- 순열: 선택된 부분행렬의 행렬식을 전개한다.
- 고윳값: $k$개의 고윳값을 선택하여 곱한다.
- 그래프: $k$개의 정점으로 이루어진 유도 부분그래프를 분석한다.

즉, 특성다항식의 계수에는 여러 크기의 부분그래프에 대한 조합론적 정보가 집약되어 있다.

## 7.2 Cauchy–Binet 공식

행렬

$$
A\in\mathbb R^{m\times n},
\qquad B\in\mathbb R^{n\times m},
\qquad m\leq n
$$

에 대해 다음이 성립한다.

$$
\boxed{
\det(AB)=
\sum_{\substack{S\subseteq\{1,\ldots,n\}\\|S|=m}}
\det(A_{:,S})\det(B_{S,:})
}
$$

특히 $B=A^\top$이면

$$
\det(AA^\top)
=
\sum_{|S|=m}\det(A_{:,S})^2.
$$

이는 행렬 곱의 행렬식을 가능한 모든 부분집합에 대한 행렬식의 합으로 분해하는 정리이다.

이 정리는 다음에 설명할 그래프의 신장 트리 개수를 계산하는 데 핵심적으로 사용된다.

# 8. 행렬식과 신장 트리: Kirchhoff의 행렬-트리 정리

행렬식이 단순히 행렬의 가역성이나 부피를 계산하는 데 사용되는 것이 아니라, 그래프의 연결 구조 개수를 정확하게 계산하는 대표적인 정리이다.

## 8.1 그래프 라플라시안(Graph Laplacian)

무방향 그래프의 인접행렬을 $A$, 차수행렬을 $D$라 하자.

$$
D=\text{diag}(d_1,\ldots,d_n)
$$

그래프 라플라시안은

$$
\boxed{L=D-A}
$$

로 정의한다.

예를 들어 삼각형 그래프에서는

$$
A=
\begin{pmatrix}
0&1&1\\
1&0&1\\
1&1&0
\end{pmatrix}
$$

이므로

$$
L=
\begin{pmatrix}
2&-1&-1\\
-1&2&-1\\
-1&-1&2
\end{pmatrix}
$$

이다.

## 8.2 행렬-트리 정리(Matrix-Tree Theorem)

그래프 $G$의 신장 트리(spanning tree) 개수를 $\tau(G)$라 하자.

신장 트리란 모든 정점을 포함하면서 순환이 없는 연결 부분그래프이다.

Kirchhoff의 행렬-트리 정리에 따르면

$$
\boxed{
\tau(G)=\det(L_{-i,-i})
}
$$

이다. 여기서 $L_{-i,-i}$는 $L$에서 $i$번째 행과 열을 제거한 행렬이다.

삼각형 그래프에서는

$$
\tau(G)
=
\det
\begin{pmatrix}
2&-1\\
-1&2
\end{pmatrix}
=4-1=3.
$$

실제로 가능한 신장 트리는 다음 세 가지이다.

$$
1-2-3
$$

$$
2-1-3
$$

$$
1-3-2
$$

즉, 하나의 행렬식으로 가능한 연결 구조의 개수를 정확하게 계산한 것이다. [math.ucdavis.edu](https://www.math.ucdavis.edu/~webfiles/undergrad_thesis/200903_Allison_OHair_DeLoera.pdf?utm_source=chatgpt.com#page=9)

## 8.3 행렬-트리 정리의 증명 원리

그래프의 정점-간선 부호 접속행렬(oriented incidence matrix)을

$$
B\in\mathbb R^{n\times m}
$$

이라 하면

$$
L=BB^\top
$$

가 성립한다.

$B$에서 임의의 한 행을 제거한 행렬을 $\widetilde B$라 하면 Cauchy–Binet 공식에 의해

$$
\begin{aligned}
\det(L_{-i,-i})
&=\det(\widetilde B\widetilde B^\top)\\
&=\sum_{\substack{S\subseteq E\\|S|=n-1}}
\det(\widetilde B_{:,S})^2.
\end{aligned}
$$

여기서 중요한 사실은

$$
\det(\widetilde B_{:,S})^2
=
\begin{cases}
1,&S\text{가 신장 트리를 구성하는 경우},\\
0,&\text{그렇지 않은 경우}
\end{cases}
$$

라는 것이다.

따라서

$$
\det(L_{-i,-i})
=\sum_{\substack{S\subseteq E\\|S|=n-1}}
\mathbf 1\{S\text{가 신장 트리}\}
=\tau(G).
$$

이 정리의 증명 구조를 요약하면 다음과 같다.

$$
\underbrace{\binom{m}{n-1}}_{\text{조합}}
\longrightarrow
\underbrace{\det(\widetilde B_{:,S})}_{\text{순열 및 행렬식}}
\longrightarrow
\underbrace{\tau(G)}_{\text{그래프 구조 개수}}
$$

## 8.4 고윳값과의 연결

연결 무방향 그래프의 라플라시안 고윳값을

$$
0=\lambda_1<\lambda_2\leq\cdots\leq\lambda_n
$$

이라 하면

$$
\boxed{
\tau(G)=\frac1n\prod_{i=2}^{n}\lambda_i
}
$$

가 성립한다.

따라서 신장 트리 개수를 고윳값만으로도 계산할 수 있다.

또한 라플라시안의 고윳값에는 다음과 같은 의미가 존재한다.

| 대수적 성질 | 그래프 이론적 의미 |
|---|---|
| $\dim\ker(L)$ | 연결 성분의 개수 |
| $\text{rank}(L)$ | 정점 개수 − 연결 성분 개수 |
| $\lambda_2>0$ | 그래프가 연결되어 있음 |
| $\lambda_2$ | 대수적 연결성(algebraic connectivity) |
| $\prod_{i=2}^n\lambda_i/n$ | 신장 트리 개수 |

# 9. 그래프의 비순환성과 행렬의 관계

인과추론에서 사용하는 DAG(Directed Acyclic Graph) 역시 행렬의 대수적 성질로 표현할 수 있다.

## 9.1 DAG와 멱영행렬(Nilpotent matrix)

정점이 $n$개인 방향 그래프의 0-1 인접행렬을 $A$라 하자.

다음 조건들은 서로 동치이다.

$$
\boxed{
\begin{aligned}
&G\text{는 DAG이다.}\\
\iff\;&\exists P:\ PAP^\top
\text{는 엄밀한 상삼각행렬이다.}\\
\iff\;&A^n=0.\\
\iff\;&\lambda_1=\cdots=\lambda_n=0.\\
\iff\;&p_A(t)=t^n.\\
\iff\;&\text{tr}(A^k)=0,\quad k=1,\ldots,n.
\end{aligned}
}
$$

여기서 $P$는 순열행렬이다.

즉, 그래프의 비순환성이라는 조합론적 조건이 행렬의 삼각화, 멱영성, 고윳값, 특성다항식, 대각합이라는 대수적 조건과 동치가 된다.

예를 들어 다음 DAG를 생각하자.

$$
1\xrightarrow{a}2\xrightarrow{c}3,
\qquad 1\xrightarrow{b}3
$$

이에 대응하는 가중 인접행렬은

$$
A=
\begin{pmatrix}
0&a&b\\
0&0&c\\
0&0&0
\end{pmatrix}
$$

이다.

$$
A^2=
\begin{pmatrix}
0&0&ac\\
0&0&0\\
0&0&0
\end{pmatrix},
\qquad
A^3=0.
$$

따라서

$$
\det(I-A)=1
$$

이며,

$$
(I-A)^{-1}=I+A+A^2
$$

이다.

단, 일반적인 실수 가중 인접행렬에서는 서로 다른 보행의 가중치가 상쇄될 수 있으므로 멱영성만으로 DAG임을 보장할 수 없다. 위 동치 조건은 0-1 인접행렬 또는 비음수 가중 인접행렬을 기준으로 한다.

## 9.2 실제 인과구조 학습 알고리즘: NOTEARS

Zheng et al. (2018)은 DAG의 비순환성 조건을 다음과 같은 하나의 실숫값 함수로 표현하였다.

가중 인접행렬을 $W\in\mathbb R^{n\times n}$이라 하자.

$$
\boxed{
h(W)=\text{tr}\left(e^{W\circ W}\right)-n
}
$$

여기서

- $\circ$: Hadamard product(원소별 곱)
- $e^A$: 행렬 지수함수(matrix exponential)

이다.

다음 필요충분조건이 성립한다.

$$
\boxed{
G(W)\text{가 DAG이다}
\iff h(W)=0
}
$$

### 증명 원리

행렬 지수함수의 정의에 의해

$$
e^{W\circ W}
=
I+\sum_{k=1}^{\infty}
\frac{(W\circ W)^k}{k!}
$$

이다.

따라서

$$
h(W)=
\sum_{k=1}^{\infty}
\frac{\text{tr}((W\circ W)^k)}{k!}.
$$

원소별 제곱을 취했으므로 모든 항이 음이 아니다.

그래프에 순환이 존재하면 어떤 $k$에 대해

$$
\text{tr}((W\circ W)^k)>0
$$

이고, 순환이 존재하지 않으면 모든 $k$에 대해

$$
\text{tr}((W\circ W)^k)=0
$$

이다.

따라서 $h(W)=0$과 DAG 조건이 동치가 된다.

### 통계적 활용

이 결과를 이용하면 DAG 추정 문제를 다음과 같이 표현할 수 있다.

$$
\begin{aligned}
\min_W\quad&
\frac{1}{2N}\|X-XW\|_F^2
+\lambda\|W\|_1\\
\text{subject to}\quad&
h(W)=0.
\end{aligned}
$$

원래는 가능한 그래프 구조들을 탐색해야 하는 조합최적화 문제였으나, 이를 미분 가능한 제약조건을 갖는 연속최적화 문제로 재정식화한 것이다.

물론 연속최적화로 변환했다고 해서 전역 최적해의 계산이나 인과구조의 통계적 식별 가능성이 자동으로 보장되는 것은 아니다.

**행렬과 그래프의 관계를 이용하여 실제 통계적 알고리즘을 개발한 대표적인 사례이다.**

원문: Zheng et al. (2018), [DAGs with NO TEARS: Continuous Optimization for Structure Learning](https://arxiv.org/abs/1803.01422?utm_source=chatgpt.com).

---

# 10. 통계학 및 인과추론과의 관계

## 10.1 구조방정식과 그래프의 경로

선형 구조방정식 모형을 생각하자.

$$
X=BX+\varepsilon
$$

여기서는 $B_{ij}$를 $X_j\to X_i$의 구조계수로 정의한다. 따라서 앞서 사용한 인접행렬 표기와는 방향이 전치되어 있다.

이를 정리하면

$$
(I-B)X=\varepsilon
$$

이고,

$$
X=(I-B)^{-1}\varepsilon
$$

이다.

그래프가 DAG라면 $B^n=0$이므로

$$
\boxed{
(I-B)^{-1}
=
I+B+B^2+\cdots+B^{n-1}
}
$$

이다.

각 행렬은 다음과 같은 의미를 가진다.

| 행렬 | 그래프 및 인과적 의미 |
|---|---|
| $I$ | 자기 자신에 대한 단위 반응 |
| $B$ | 직접효과 |
| $B^2$ | 간선 2개를 경유하는 간접효과 |
| $B^3$ | 간선 3개를 경유하는 간접효과 |
| $(I-B)^{-1}$ | 모든 방향 경로를 통한 효과의 합 |

선형 인과 SEM에서는 이러한 경로별 효과의 합이 총 인과효과 계산과 연결된다. [Project Euclid](https://projecteuclid.org/journals/annals-of-statistics/volume-38/issue-3/Trek-separation-for-Gaussian-graphical-models/10.1214/09-AOS760.pdf?utm_source=chatgpt.com#page=12)

### 예제

다음 구조방정식을 생각하자.

$$
\begin{aligned}
X_1&=\varepsilon_1,\\
X_2&=aX_1+\varepsilon_2,\\
X_3&=bX_1+cX_2+\varepsilon_3.
\end{aligned}
$$

이에 대응하는 구조계수행렬은

$$
B=
\begin{pmatrix}
0&0&0\\
a&0&0\\
b&c&0
\end{pmatrix}
$$

이다.

그러면

$$
B^2=
\begin{pmatrix}
0&0&0\\
0&0&0\\
ac&0&0
\end{pmatrix}
$$

이므로

$$
(I-B)^{-1}
=
\begin{pmatrix}
1&0&0\\
a&1&0\\
b+ac&c&1
\end{pmatrix}.
$$

따라서 $X_1$이 $X_3$에 미치는 총 인과효과는

$$
\boxed{
\frac{\partial}{\partial x}
E[X_3\mid do(X_1=x)]
=b+ac
}
$$

이다.

이는 직접경로와 간접경로의 효과를 합산한 결과이다.

$$
\underbrace{b}_{1\to3}
+
\underbrace{ac}_{1\to2\to3}
$$

---

## 10.2 공분산행렬과 그래프

오차항의 공분산행렬을

$$
\Omega=\text{Cov}(\varepsilon)
$$

라 하면,

$$
X=(I-B)^{-1}\varepsilon
$$

이므로

$$
\boxed{
\Sigma
=
(I-B)^{-1}\Omega(I-B)^{-\top}
}
$$

이다.

즉, 관측변수의 공분산행렬은 그래프의 방향 경로 구조와 오차항의 공분산 구조에 의해 결정된다.

행렬식을 취하면

$$
\begin{aligned}
\det(\Sigma)
&=\det((I-B)^{-1})
\det(\Omega)
\det((I-B)^{-\top})\\
&=\frac{\det(\Omega)}{\det(I-B)^2}.
\end{aligned}
$$

그런데 DAG에서는

$$
\det(I-B)=1
$$

이므로

$$
\boxed{\det(\Sigma)=\det(\Omega)}
$$

이다.

특히 오차항들이 서로 비상관이라면

$$
\Omega=
\text{diag}(\sigma_1^2,\ldots,\sigma_n^2)
$$

이므로

$$
\boxed{
\det(\Sigma)=\prod_{i=1}^{n}\sigma_i^2
}
$$

가 성립한다.

이 결과에는 정규분포 가정이 필요하지 않다. 유한한 2차 적률과 선형 구조방정식, 비순환성 등의 조건으로부터 얻어지는 결과이다.

---

## 10.3 조건부 독립성과 행렬식

다변량 정규분포를 따르는 세 확률변수

$$
(X_1,X_2,X_3)^\top\sim N_3(\mu,\Sigma)
$$

를 생각하자.

공분산행렬은

$$
\Sigma=
\begin{pmatrix}
\sigma_{11}&\sigma_{12}&\sigma_{13}\\
\sigma_{21}&\sigma_{22}&\sigma_{23}\\
\sigma_{31}&\sigma_{32}&\sigma_{33}
\end{pmatrix}
$$

이다.

조건부 공분산은

$$
\text{Cov}(X_1,X_2\mid X_3)
=
\sigma_{12}
-\frac{\sigma_{13}\sigma_{32}}{\sigma_{33}}
$$

이다.

정규분포 가정하에서는 조건부 독립성과 조건부 공분산이 0이라는 조건이 동치이므로

$$
X_1\perp X_2\mid X_3
$$

$$
\iff
\sigma_{12}\sigma_{33}
-\sigma_{13}\sigma_{32}=0
$$

$$
\iff
\boxed{
\det
\begin{pmatrix}
\sigma_{12}&\sigma_{13}\\
\sigma_{32}&\sigma_{33}
\end{pmatrix}=0
}
$$

이다.

즉, 그래프의 조건부 독립성 구조를 공분산행렬의 소행렬식에 관한 다항식 제약조건으로 표현할 수 있다.

이러한 관계를 연구하는 분야가 **대수적 통계학(Algebraic Statistics)**이다.

## 10.4 정밀도행렬(Precision matrix)

양의 정부호 공분산행렬 $\Sigma$에 대해

$$
\Theta=\Sigma^{-1}
$$

를 정밀도행렬이라 한다.

다변량 정규분포에서는

$$
\boxed{
\Theta_{ij}=0
\iff
X_i\perp X_j\mid X_{V\setminus\{i,j\}}
}
$$

가 성립한다.

또한 역행렬의 여인수 표현에 의해

$$
\Theta_{ij}
=
\frac{(-1)^{i+j}\det(\Sigma_{-j,-i})}
{\det(\Sigma)}
$$

이다.

따라서 다음과 같은 연결이 성립한다.

$$
\boxed{
\text{소행렬식}
\longleftrightarrow
\text{역행렬의 영원소}
\longleftrightarrow
\text{조건부 독립성}
\longleftrightarrow
\text{그래프의 간선 부재}
}
$$

이는 Gaussian Graphical Model과 Graphical Lasso의 이론적 기반이다.

단, 정밀도행렬이 나타내는 그래프는 일반적으로 조건부 의존성을 나타내는 무방향 그래프이지, 인과 방향까지 식별하는 그래프는 아니다.

---

# 11. 보다 심화된 이론: Trek Separation

앞서 설명한 조건부 독립성과 소행렬식의 관계를 더욱 일반화한 연구가 존재한다.

Sullivant, Talaska, Draisma(2010)의 **Trek Separation for Gaussian Graphical Models**이다.

이 연구에서는 공분산행렬의 부분행렬에 대한 계수 제약

$$
\text{rank}(\Sigma_{A,B})\leq r
$$

이 어떠한 그래프 구조에 의해 발생하는지를 연구한다.

계수 조건은 다시 행렬식 조건으로 표현할 수 있다.

$$
\text{rank}(\Sigma_{A,B})\leq r
$$

$$
\iff
\text{모든 }(r+1)\times(r+1)
\text{ 소행렬식이 }0.
$$

이를 그래프의 trek이라는 경로 구조와 연결한다.

특히 해당 논문의 증명에는 다음 개념들이 직접 사용된다.

- 행렬식의 조합론적 전개
- 방향 그래프의 경로
- 공분산행렬의 분해
- 경로들의 교차 여부
- 행렬의 계수 제약
- 조건부 독립성의 일반화

즉, 질문에서 제시한 행렬, 순열·조합, 행렬식, 그래프가 실제 수리통계학 연구에서 동시에 등장하는 사례이다. [Project Euclid](https://projecteuclid.org/journals/annals-of-statistics/volume-38/issue-3/Trek-separation-for-Gaussian-graphical-models/10.1214/09-AOS760.pdf?utm_source=chatgpt.com#page=1)

---

# 12. 시공간적 인과효과 및 전파 모델링과의 관계

현재 관심을 두고 있는 시공간적 사건의 반응과 전파 문제에도 이러한 수학적 관계가 직접 적용된다.

예를 들어 $n$개 관측소의 시계열에 대해 다음 모형을 가정하자.

$$
X_t=BX_{t-1}+\varepsilon_t.
$$

시점 $t$에 관측소 $j$의 상태에 크기 $\delta$의 외생적 충격을 가하면, 동일한 후속 오차항을 기준으로 $h$시점 이후 상태 변화는

$$
\Delta X_{t+h}=B^he_j\delta
$$

이다.

따라서 관측소 $i$의 반응은

$$
\boxed{
\Delta X_{i,t+h}=(B^h)_{ij}\delta
}
$$

이다.

이는 다음과 같은 해석을 가진다.

| 수학적 대상 | 시공간 전파에서의 의미 |
|---|---|
| $B_{ij}$ | 한 시점 이후의 직접 전파계수 |
| $B^h$ | $h$시점 이후의 누적 경로별 전파효과 |
| $\text{tr}(B^h)$ | 자기 자신으로 돌아오는 보행의 가중합 |
| $\rho(B)$ | 시스템의 점근적 안정성 |
| $(I-B)^{-1}$ | 안정적인 시스템에서 전체 시차의 충격반응 합 |
| $\det(zI-B)$ | 시스템의 특성다항식 |
| $\Sigma$ | 관측소 간 통계적 의존 구조 |

특히 스펙트럴 반경

$$
\rho(B)=\max_i|\lambda_i(B)|
$$

에 대해

$$
\rho(B)<1
\iff
\lim_{h\to\infty}B^h=0
$$

이 성립한다.

따라서 모든 초기 충격의 장기적인 소멸 여부를 고윳값을 통해 판단할 수 있다.

또한 이 조건하에서

$$
\sum_{h=0}^{\infty}B^h=(I-B)^{-1}
$$

이므로 전체 시차에 걸친 누적 충격반응을 계산할 수 있다.

물론 실제 해양 현상에서는 전파계수가 시간, 공간, 기상 조건 등에 따라 달라질 수 있다. 위 모형은 시간불변 선형 시스템을 가정한 가장 기초적인 형태이며, 추정된 시계열 회귀계수가 자동으로 인과계수가 되는 것도 아니다.

---

# 13. 관련 수학 분야 및 참고문헌

| 분야 | 주요 연구 대상 | 관련성 |
|---|---|---|
| Enumerative Combinatorics | 순열, 조합, 구조의 개수 | 행렬식의 조합론적 해석 |
| Algebraic Combinatorics | 대수학을 이용한 조합 구조 분석 | 행렬식, 경로, 순환 |
| Combinatorial Matrix Theory | 행렬의 조합론적 성질 | 매칭, 행렬식, 영원소 구조 |
| Algebraic Graph Theory | 행렬 및 군론을 이용한 그래프 분석 | 인접행렬, 순열행렬 |
| Spectral Graph Theory | 그래프 행렬의 고윳값 분석 | 연결성, 확산, 안정성 |
| Algebraic Statistics | 통계모형의 대수적 제약 | 공분산행렬, 식별성 |
| Probabilistic Graphical Models | 확률분포와 그래프의 관계 | 조건부 독립성 |
| Causal Discovery | 데이터로부터 인과구조 추정 | DAG, 행렬 최적화 |
| Network Dynamical Systems | 네트워크상의 동역학 | 충격반응, 전파, 안정성 |

## 13.1 교재

| 저자 | 교재 | 주요 내용 |
|---|---|---|
| Godsil & Royle | Algebraic Graph Theory (2001) | 행렬, 순열, 그래프 |
| Brualdi & Ryser | Combinatorial Matrix Theory (1991) | 행렬식, 퍼머넌트, 조합론 |
| Fan Chung | Spectral Graph Theory (1997) | 라플라시안, 고윳값 |
| Richard Stanley | Enumerative Combinatorics, Vol. 1 | 순열, 조합, 생성함수 |
| Seth Sullivant | Algebraic Statistics (2018) | 행렬식, 통계모형, 그래프 |
| Steffen Lauritzen | Graphical Models (1996) | 확률분포, 조건부 독립성 |

## 13.2 주요 논문 및 공개 자료

| 문헌 | 핵심 내용 |
|---|---|
| [An Introduction to Algebraic Graph Theory](https://www.geneseo.edu/~aguilar/public/assets/courses/310/algebraic-graph-theory.pdf?utm_source=chatgpt.com#page=54) | 인접행렬, 보행, 스펙트럼 |
| [Valiant (1979), The Complexity of Computing the Permanent](https://www.math.cmu.edu/users/af1p/Teaching/MCC17/Papers/permanent.pdf?utm_source=chatgpt.com#page=1) | 행렬식과 퍼머넌트의 계산복잡도 차이 |
| [Sullivant et al. (2010), Trek Separation for Gaussian Graphical Models](https://arxiv.org/abs/0812.1938?utm_source=chatgpt.com) | 그래프와 공분산행렬의 계수 제약 |
| [Draisma et al. (2013), Positivity for Gaussian Graphical Models](https://arxiv.org/abs/1210.0390?utm_source=chatgpt.com) | 공분산행렬의 소행렬식 전개 |
| [Zheng et al. (2018), DAGs with NO TEARS](https://arxiv.org/abs/1803.01422?utm_source=chatgpt.com) | DAG 조건의 연속최적화 표현 |
| [Determinantal Generalizations of Instrumental Variables](https://par.nsf.gov/servlets/purl/10058551?utm_source=chatgpt.com#page=1) | 소행렬식을 이용한 인과계수 식별 |

---

# 14. 학습 방향 제안

**ChatGPT의 의견임.**

통계학 대학원 수준의 인과추론 이론 및 알고리즘 개발을 목표로 한다면, 일반적인 그래프 이론 전체를 학습하기보다 다음 순서로 학습하는 것이 효율적이라고 판단한다.

| 단계 | 학습 내용 |
|---|---|
| 1 | 순열, 순환 분해, 순열행렬, 순열의 부호 |
| 2 | 행렬식, 소행렬식, Cauchy–Binet 공식 |
| 3 | 인접행렬, 접속행렬, 그래프 라플라시안 |
| 4 | 행렬 거듭제곱, 경로, 순환, 신장 트리 |
| 5 | 고윳값, 특성다항식, 스펙트럴 반경 |
| 6 | Matrix-Tree Theorem |
| 7 | Lindström–Gessel–Viennot Lemma |
| 8 | 공분산행렬, 정밀도행렬, Schur complement |
| 9 | SEM, Path Tracing Rule, Trek Rule |
| 10 | Trek Separation, Half-Trek Criterion |
| 11 | 인과구조 식별 및 연속최적화 알고리즘 |
| 12 | 시공간 네트워크상의 인과효과 전파 |

특히 **Lindström–Gessel–Viennot Lemma와 Trek Separation Theorem**을 주목할 필요가 있다. 전자는 행렬식을 서로 교차하지 않는 경로들의 조합론적 구조와 연결하며, 후자는 이러한 수학적 원리를 통계적 그래프 모형의 계수 제약으로 확장한다.

결국 전체 관계를 다음과 같이 요약할 수 있다.

$$
\boxed{
\begin{gathered}
\text{순열과 조합}\\
\updownarrow\\
\text{행렬식과 행렬 연산}\\
\updownarrow\\
\text{그래프의 경로와 순환 구조}\\
\updownarrow\\
\text{공분산 및 조건부 독립성}\\
\updownarrow\\
\text{인과구조와 인과효과의 식별}
\end{gathered}
}
$$

선형대수학에서 행렬식을 단순히 가역성 판단이나 부피 계산을 위한 함수로만 학습하면 이러한 연결을 발견하기 어렵다. **행렬식을 조합론적 구조의 부호 있는 합으로 이해하는 것**이 선형대수학에서 그래프 이론과 대수적 통계학으로 넘어가는 중요한 출발점이다.