# 관계 (Relation)

## 1. 관계의 정의

두 집합 $A,B$ 사이의 **이항관계(binary relation)** $R$은 곱집합 $A\times B$의 부분집합이다.

$$R\subseteq A\times B.$$

$(a,b)\in R$이면 $a$와 $b$가 관계 $R$에 있다고 하며, 이를 $aRb$로 표기한다. 특히 $R\subseteq A\times A$이면 $R$을 집합 $A$ 위의 관계라 한다.

### 술어와 관계

두 변수에 대한 술어(predicate) $P(x,y)$가 주어지면, 이를 만족하는 순서쌍들의 집합으로 관계를 정의할 수 있다.

$$R=\{(x,y)\in A\times B\mid P(x,y)\}.$$

즉, 모든 $(x,y)\in A\times B$에 대해

$$xRy\Leftrightarrow(x,y)\in R\Leftrightarrow P(x,y).$$

술어는 관계를 기술하는 조건이고, 관계는 그 조건을 만족하는 순서쌍의 집합이다. 정의역과 공역에 해당하는 두 집합까지 명시적으로 보존하려는 경우에는 $(A,B,R)$로 관계의 데이터를 나타낼 수 있으나, 여기서는 $R$ 자체를 순서쌍의 집합으로 정의한다.

예를 들어 양의 정수 집합에서 약수관계(divisibility relation)는 다음과 같다.

$$x\mid y\Leftrightarrow\exists k\in\mathbb N_{>0},\ (y=kx).$$

$2\mid 6$은 참이고 $4\mid 6$은 거짓이다.

### 관계의 정의역과 치역

관계 $R\subseteq A\times B$에 대해 다음을 정의한다.

- 정의역(domain): $\text{dom}(R)=\{a\in A\mid\exists b\in B,\ (a,b)\in R\}$이다.
- 치역(range, image): $\text{ran}(R)=\{b\in B\mid\exists a\in A,\ (a,b)\in R\}$이다.

이는 곱집합의 자연사영에 의한 상집합이다.

$$\text{dom}(R)=\pi_1(R),\qquad\text{ran}(R)=\pi_2(R).$$

일반적으로 $\text{dom}(R)\subseteq A$, $\text{ran}(R)\subseteq B$이며, 등호가 반드시 성립하는 것은 아니다.

### 관계, 대응 및 함수

관계 $R$은 각 $a\in A$에 대해 집합값 대응(set-valued correspondence) $F_R$을 정의한다.

$$F_R:A\to\mathcal P(B),\qquad F_R(a)=\{b\in B\mid aRb\}.$$

하나의 원소에 여러 원소가 대응하거나 아무 원소도 대응하지 않을 수 있다. 반대로 이러한 집합값 대응으로부터 $R$을 복원할 수 있다.

관계가 다음 조건을 만족할 때, $R$은 함수 $f:A\to B$의 그래프이다.

$$\forall a\in A,\ \exists!b\in B,\ (aRb).$$

이때 $R=\{(a,f(a))\mid a\in A\}$이다. 따라서 함수는 각 입력에 정확히 하나의 출력이 대응하는 특별한 관계이다. 사상(map, mapping)은 집합론에서 함수와 같은 의미로 사용한다.

## 2. 관계의 연산

### 역관계 (Inverse relation, converse relation)

$R\subseteq A\times B$의 역관계는 순서쌍의 성분을 교환하여 얻는다.

$$R^{-1}=\{(b,a)\in B\times A\mid(a,b)\in R\}.$$

따라서 $bR^{-1}a\Leftrightarrow aRb$이며, 다음이 성립한다.

$$\begin{aligned}
(R^{-1})^{-1}&=R,\\
\text{dom}(R^{-1})&=\text{ran}(R),\\
\text{ran}(R^{-1})&=\text{dom}(R).
\end{aligned}$$

역관계는 항상 정의되지만, 함수의 역관계가 역함수가 되려면 원래 함수가 전단사여야 한다(정의역과 공역을 서로 교환하는 역함수 기준).

### 합성관계 (Composition of relations)

$R\subseteq A\times B$와 $S\subseteq B\times C$의 합성은 다음과 같다.

$$S\circ R=\{(a,c)\in A\times C\mid\exists b\in B,\ (aRb\land bSc)\}.$$

즉, $R$을 먼저 적용하고 $S$를 나중에 적용한다. (중간 원소 $b$, 대응되는 $c$는 유일할 필요가 없다.)

### 항등관계 (Identity relation, diagonal relation)

$$\Delta_A=\{(a,a)\mid a\in A\}\subseteq A\times A.$$

모든 관계 $R\subseteq A\times B$에 대해 $R\circ\Delta_A=R=\Delta_B\circ R$이다.

### 관계의 연산에 관한 정리

**정리 1 (합성의 결합법칙).** $R\subseteq A\times B$, $S\subseteq B\times C$, $T\subseteq C\times D$이면

$$T\circ(S\circ R)=(T\circ S)\circ R.$$

증명: 임의의 $(a,d)\in A\times D$에 대해

$$\begin{aligned}
(a,d)\in T\circ(S\circ R)
&\Leftrightarrow\exists c\in C,\ ((a,c)\in S\circ R\land cTd)\\
&\Leftrightarrow\exists b\in B,\ \exists c\in C,\ (aRb\land bSc\land cTd)\\
&\Leftrightarrow\exists b\in B,\ (aRb\land(b,d)\in T\circ S)\\
&\Leftrightarrow(a,d)\in(T\circ S)\circ R.
\end{aligned}$$

따라서 외연성에 의해 성립한다. 관계의 합성은 일반적으로 교환적이지 않다.

**정리 2 (합성의 역관계).**

$$ (S\circ R)^{-1}=R^{-1}\circ S^{-1}. $$

증명: 임의의 $(c,a)\in C\times A$에 대해

$$\begin{aligned}
(c,a)\in(S\circ R)^{-1}
&\Leftrightarrow(a,c)\in S\circ R\\
&\Leftrightarrow\exists b\in B,\ (aRb\land bSc)\\
&\Leftrightarrow\exists b\in B,\ (cS^{-1}b\land bR^{-1}a)\\
&\Leftrightarrow(c,a)\in R^{-1}\circ S^{-1}.
\end{aligned}$$

## 3. 관계의 성질 (Properties of relations)

집합 $A$ 위의 관계 $R\subseteq A\times A$에 대해 다음 성질을 정의한다.

| 성질 | 정의 |
|---|---|
| 반사성 (Reflexivity) | $\forall a\in A,\ (aRa)$ |
| 비반사성 (Irreflexivity) | $\forall a\in A,\ \neg(aRa)$ |
| 대칭성 (Symmetry) | $\forall a,b\in A,\ (aRb\to bRa)$ |
| 반대칭성 (Antisymmetry) | $\forall a,b\in A,\ ((aRb\land bRa)\to a=b)$ |
| 비대칭성 (Asymmetry) | $\forall a,b\in A,\ (aRb\to\neg(bRa))$ |
| 추이성 (Transitivity) | $\forall a,b,c\in A,\ ((aRb\land bRc)\to aRc)$ |
| 연결성 (Connexity) | $\forall a,b\in A,\ (a\ne b\to(aRb\lor bRa))$ |

연결성은 서로 다른 두 원소가 항상 비교 가능함(comparability)을 의미한다. 전체성(totality) 또는 완전성(completeness)이라는 용어를 쓰는 문헌도 있으며, 모든 쌍에 대해 $aRb\lor bRa$를 요구하는 정의도 있다. 여기서는 서로 다른 원소에 대한 조건을 연결성이라 부른다. 부분순서의 경우 반사성이 이미 있으므로 두 조건은 동치이다.

### 성질의 구분

- 비반사성은 반사성의 논리적 부정과 다르다. 반사성의 부정은 $\exists a\in A,\ \neg(aRa)$이다.
- 반대칭성은 대칭성의 부정이 아니다. 등호관계는 대칭적이면서 반대칭적이다.
- 비대칭성은 비반사성과 반대칭성을 동시에 만족하는 것과 동치이다. 추이적이고 비반사적인 관계는 비대칭적이다.
- 연결성만으로 순서관계가 되는 것은 아니다. 예를 들어 $A=\{1,2,3\}$에서 $R=\{(1,2),(2,3),(3,1)\}$는 연결적이지만 추이적이지 않다.

### 집합연산을 이용한 표현

| 성질 | 관계의 연산을 이용한 동치 조건 |
|---|---|
| 반사성 | $\Delta_A\subseteq R$ |
| 비반사성 | $R\cap\Delta_A=\varnothing$ |
| 대칭성 | $R=R^{-1}$ |
| 반대칭성 | $R\cap R^{-1}\subseteq\Delta_A$ |
| 비대칭성 | $R\cap R^{-1}=\varnothing$ |
| 추이성 | $R\circ R\subseteq R$ |
| 연결성 | $R\cup R^{-1}\cup\Delta_A=A\times A$ |

## 4. 관계의 종류

| 관계 | 영어 | 필요충분조건 |
|---|---|---|
| 준순서 | Preorder | 반사성, 추이성 |
| 동치관계 | Equivalence relation | 반사성, 대칭성, 추이성 |
| 부분순서 | Partial order | 반사성, 반대칭성, 추이성 |
| 전순서 | Total order, linear order | 부분순서이며 연결적이다. |
| 엄격한 부분순서 | Strict partial order | 비반사성, 추이성 |
| 엄격한 전순서 | Strict total order | 엄격한 부분순서이며 연결적이다. |

등호관계 $=$는 동치관계이면서 부분순서이고, 실수 집합에서의 $\le$는 전순서이다. 멱집합 위의 포함관계 $\subseteq$는 부분순서이지만 일반적으로 전순서는 아니다.

## 5. 순서관계 (Order relations)

### 부분순서집합과 전순서집합

집합 $P$와 그 위의 부분순서 $\le$로 이루어진 순서쌍 $(P,\le)$를 부분순서집합(partially ordered set, poset)이라 한다. 여기서 $\le$는 수의 대소관계로 한정하지 않는 일반적인 순서 기호이다.

두 원소 $x,y\in P$에 대해 $x\le y\lor y\le x$이면 비교 가능하다고 한다. 모든 쌍이 비교 가능하면 전순서집합(totally ordered set)이다.

부분순서에서 대응하는 엄격한 순서는 다음과 같이 정의한다.

$$x<y\Leftrightarrow(x\le y\land x\ne y).$$

반대로 엄격한 부분순서 $<$로부터 $x\le y\Leftrightarrow(x<y\lor x=y)$를 정의하면 부분순서를 얻는다.

### 최소·최대원소와 극소·극대원소

부분순서집합 $(P,\le)$의 부분집합 $S\subseteq P$에 대해 다음을 정의한다. 모든 정의에서 해당 원소는 $S$에 속해야 한다.

| 용어 | 정의 |
|---|---|
| 최소원소 (Least element, minimum) $m$ | $m\in S\land\forall x\in S,\ (m\le x)$ |
| 최대원소 (Greatest element, maximum) $M$ | $M\in S\land\forall x\in S,\ (x\le M)$ |
| 극소원소 (Minimal element) $m$ | $m\in S\land\neg\exists x\in S,\ (x<m)$ |
| 극대원소 (Maximal element) $M$ | $M\in S\land\neg\exists x\in S,\ (M<x)$ |

극소원소는 자신보다 엄격히 작은 원소가 없는 원소이다. 모든 원소보다 작거나 같을 필요는 없다. 극대원소도 동일한 방식으로 이해한다.

$$\begin{aligned}
m\text{이 극소원소}&\Leftrightarrow m\in S\land\forall x\in S,\ (x\le m\to x=m),\\
M\text{이 극대원소}&\Leftrightarrow M\in S\land\forall x\in S,\ (M\le x\to x=M).
\end{aligned}$$

- 최소원소가 존재하면 유일한 극소원소이다. 최대원소가 존재하면 유일한 극대원소이다.
- 극소원소가 반드시 최소원소인 것은 아니며, 극소원소는 여러 개 존재할 수 있다. 극대원소와 최대원소도 마찬가지이다.
- 전순서에서 극소원소와 최소원소는 일치하며, 극대원소와 최대원소도 일치한다.
- 최소원소와 최대원소는 존재한다면 각각 유일하다. 예를 들어 두 최소원소 $m,m'$가 존재하면 $m\le m'$와 $m'\le m$이므로 반대칭성에 의해 $m=m'$이다.

예를 들어 $S=\{\{1\},\{2\},\{1,2\}\}$를 포함관계로 순서화하면 $\{1\}$과 $\{2\}$는 서로 비교 불가능한 극소원소이며 최소원소는 존재하지 않는다. $\{1,2\}$는 최대원소이다. 한편 $(\mathcal P(X),\subseteq)$에서는 $\varnothing$가 최소원소이고 $X$가 최대원소이다.

### 상계·하계와 상한·하한

부분집합 $S\subseteq P$에 대해 다음을 정의한다.

- 상계(upper bound): $u\in P$이면서 $\forall x\in S,\ (x\le u)$이다.
- 하계(lower bound): $l\in P$이면서 $\forall x\in S,\ (l\le x)$이다.
- 상한(supremum, least upper bound): 상계들의 집합의 최소원소이며 $\sup S$로 표기한다.
- 하한(infimum, greatest lower bound): 하계들의 집합의 최대원소이며 $\inf S$로 표기한다.

상계와 하계는 $S$의 원소일 필요가 없다. 상한과 하한도 마찬가지이다. 반면 최대원소와 최소원소는 반드시 $S$에 속한다. 따라서 $\sup S\in S$이면 $\sup S=\max S$이며, $\inf S\in S$이면 $\inf S=\min S$이다.

예를 들어 실수의 통상적인 순서에서 $S=(0,1)$은 최소원소와 최대원소가 없지만 $\inf S=0$, $\sup S=1$이다.

### 하세 다이어그램 (Hasse diagram)

유한 부분순서집합의 관계를 시각화하는 다이어그램이다. $b$가 $a$를 덮는다(covers)는 것은 다음을 뜻한다.

$$a<b\land\neg\exists c\in P,\ (a<c\land c<b).$$

작은 원소를 아래에, 큰 원소를 위에 배치하며 덮임관계만 선으로 연결한다. 반사적 루프와 추이성으로 유도되는 간선은 생략한다.

예를 들어 $(\mathcal P(\{1,2\}),\subseteq)$의 하세 다이어그램은 다음과 같다.

```mermaid
flowchart BT
    E["∅"] --- A["{1}"]
    E --- B["{2}"]
    A --- U["{1,2}"]
    B --- U
```

## 6. 동치관계와 동치류 (Equivalence relations and equivalence classes)

### 정의

집합 $X$ 위의 관계 $E\subseteq X\times X$가 반사적, 대칭적, 추이적이면 동치관계라 한다. 일반적으로 $xEy$ 또는 $x\sim y$로 표기한다. (또는 $\equiv$나 $\approx$)


| 성질 | 정의 |
|---|---|
| 반사성 (Reflexivity) | $\forall a\in A,\ (aRa)$ |
| 대칭성 (Symmetry) | $\forall a,b\in A,\ (aRb\to bRa)$ |
| 추이성 (Transitivity) | $\forall a,b,c\in A,\ ((aRb\land bRc)\to aRc)$ |


각 $x\in X$에 대한 동치류(equivalence class)는 다음과 같다.

$$[x]_E=\{y\in X\mid xEy\}.$$

대칭성에 의해 $[x]_E=\{y\in X\mid yEx\}$로 정의해도 동일하다. 동치관계가 명확한 경우 $[x]$로 줄여 표기한다. $x$를 동치류의 대표원(representative)이라 한다. 하나의 동치류에는 여러 대표원이 있을 수 있다.

### 동치류의 기본 정리

**정리 3.** 임의의 $x\in X$에 대해 $x\in[x]_E$이다. 따라서 $[x]_E\ne\varnothing$이다.

증명: 반사성에 의해 $xEx$이고 동치류의 정의에 의해 성립한다.

**정리 4.** 임의의 $x,y\in X$에 대해 다음 조건들은 서로 동치이다.

$$xEy\Leftrightarrow[x]_E=[y]_E\Leftrightarrow[x]_E\cap[y]_E\ne\varnothing.$$

증명:

1. $xEy$라고 가정한다. $z\in[x]_E$이면 $xEz$이며 대칭성에 의해 $yEx$이다. 추이성에 의해 $yEz$이므로 $z\in[y]_E$이다. 따라서 $[x]_E\subseteq[y]_E$이다. 반대 포함관계는 $x,y$를 교환하여 얻으므로 $[x]_E=[y]_E$이다.
2. $[x]_E=[y]_E$이면 정리 3에 의해 $x\in[x]_E\cap[y]_E$이므로 교집합은 비어 있지 않다.
3. $z\in[x]_E\cap[y]_E$인 $z$가 존재하면 $xEz$이고 $yEz$이다. 대칭성에 의해 $zEy$이고 추이성에 의해 $xEy$이다.

세 조건 사이의 순환적인 함의가 증명되었으므로 서로 동치이다. 따라서 서로 다른 동치류는 서로소이며, 두 동치류는 같거나 서로소이다.

## 7. 분할과 몫집합 (Partitions and quotient sets)

### 분할의 정의

집합 $X$의 분할(partition) $\Pi$는 다음 조건을 만족하는 부분집합들의 집합족이다.

1. $\varnothing\notin\Pi$이다.
2. $\displaystyle\bigcup_{B\in\Pi}B=X$이다.
3. 서로 다른 $B,C\in\Pi$에 대해 $B\cap C=\varnothing$이다.

각 $B\in\Pi$를 블록(block)이라 한다. 위 조건에 의해 $X$의 각 원소는 정확히 하나의 블록에 속한다. 이 정의에서는 공집합의 분할을 빈 집합족으로 허용한다.

### 몫집합과 자연 몫사상

동치관계 $E$에 대한 몫집합(quotient set)을 다음과 같이 정의한다.

$$X/E=\{[x]_E\mid x\in X\}.$$

몫집합의 원소는 $X$의 원소가 아니라 동치류라는 부분집합이다. $X/E$ 자체는 $\mathcal P(X)$의 부분집합이며, 일반적인 함수의 상집합(image)과 혼동하지 않는다. 관계를 $\sim$로 표기하면 $X/{\sim}$로 쓴다.

자연 몫사상(canonical quotient map, canonical projection)은 각 원소를 자신의 동치류에 대응시킨다.

$$\pi_E:X\to X/E,\qquad x\mapsto[x]_E.$$

$\pi_E$는 전사이며, 정리 4에 의해

$$\pi_E(x)=\pi_E(y)\Leftrightarrow xEy.$$

예를 들어 $n\in\mathbb N_{>0}$에 대해 정수 집합의 합동관계(congruence modulo $n$)를

$$a\sim b\Leftrightarrow n\mid(a-b)\Leftrightarrow\exists k\in\mathbb Z,\ (a-b=kn)$$

로 정의하면 몫집합은 $\mathbb Z/n\mathbb Z=\{[0],[1],\ldots,[n-1]\}$이며 정확히 $n$개의 동치류를 갖는다.

### 동치관계로부터 분할의 구성

**정리 5.** 집합 $X$ 위의 동치관계 $E$에 대해 $X/E$는 $X$의 분할이다.

증명:

- 정리 3에 의해 모든 동치류는 비공집합이다.
- 각 $x\in X$는 $[x]_E$에 속하므로 $\bigcup_{x\in X}[x]_E=X$이다.
- 정리 4에 의해 두 동치류가 교집합을 가지면 동일하다. 따라서 서로 다른 동치류는 서로소이다.

그러므로 $X/E$는 분할의 세 조건을 모두 만족한다.

### 분할로부터 동치관계의 구성

집합 $X$의 분할 $\Pi$가 주어졌을 때, 같은 블록에 속하는 원소들을 연결하는 관계를 정의한다.

$$R_\Pi=\{(x,y)\in X\times X\mid\exists B\in\Pi,\ (x\in B\land y\in B)\}.$$

**정리 6.** $R_\Pi$는 $X$ 위의 동치관계이다.

증명:

- 반사성: 모든 $x\in X$는 어떤 블록 $B\in\Pi$에 속하므로 $xR_\Pi x$이다.
- 대칭성: $xR_\Pi y$이면 두 원소가 같은 블록에 속하므로 $yR_\Pi x$이다.
- 추이성: $xR_\Pi y$이고 $yR_\Pi z$이면 어떤 블록 $B,C\in\Pi$에 대해 $x,y\in B$이고 $y,z\in C$이다. $y\in B\cap C$이므로 분할의 서로소성에 의해 $B=C$이다. 따라서 $x,z\in B$이고 $xR_\Pi z$이다.

### 동치관계와 분할의 일대일 대응

$\text{Eq}(X)$를 $X$ 위의 모든 동치관계의 집합, $\text{Part}(X)$를 $X$의 모든 분할의 집합이라 하자. 다음 두 사상을 정의한다.

$$\begin{aligned}
\Phi:\text{Eq}(X)&\to\text{Part}(X),\qquad E\mapsto X/E,\\
\Psi:\text{Part}(X)&\to\text{Eq}(X),\qquad\Pi\mapsto R_\Pi.
\end{aligned}$$

**정리 7.** $\Phi$와 $\Psi$는 서로의 역함수이다. 즉,

$$R_{X/E}=E,\qquad X/R_\Pi=\Pi.$$

증명 (첫 번째 항등식): 임의의 $x,y\in X$에 대해

$$\begin{aligned}
(x,y)\in R_{X/E}
&\Leftrightarrow\exists B\in X/E,\ (x\in B\land y\in B)\\
&\Leftrightarrow\exists z\in X,\ (zEx\land zEy)\\
&\Leftrightarrow xEy\\
&\Leftrightarrow(x,y)\in E.
\end{aligned}$$

세 번째 동치의 정방향은 대칭성과 추이성에 의해 성립하며, 역방향은 $z=x$를 택하면 반사성과 $xEy$에 의해 성립한다. 따라서 $R_{X/E}=E$이다.

증명 (두 번째 항등식): 임의의 $x\in X$에 대해 $x$를 포함하는 유일한 블록을 $B_x\in\Pi$라 하자. 정의에 의해

$$\begin{aligned}
y\in[x]_{R_\Pi}
&\Leftrightarrow xR_\Pi y\\
&\Leftrightarrow y\in B_x.
\end{aligned}$$

따라서 $[x]_{R_\Pi}=B_x$이고 모든 동치류는 분할의 블록이다. 반대로 모든 블록은 비공집합이므로 각 블록에서 원소 $x$ 하나를 택해 그 블록이 $[x]_{R_\Pi}$와 같음을 보일 수 있다. 따라서 $X/R_\Pi=\Pi$이다.

결국 $\Psi\circ\Phi=\text{id}_{\text{Eq}(X)}$이고 $\Phi\circ\Psi=\text{id}_{\text{Part}(X)}$이므로 두 집합 사이에 전단사가 존재한다.

주의: $X/(X/E)=E$라는 표현은 적절하지 않다. $X/E$는 분할로서 순서쌍의 관계가 아니므로, 관계를 복원할 때에는 $R_{X/E}$라는 별도의 연산을 사용해야 한다.

### 예제: 분할, 관계 및 몫집합

$X=\{1,2,3,4,5\}$, $\Pi=\{\{1,2\},\{3\},\{4,5\}\}$라 하자. 각 블록 내부의 모든 순서쌍을 모으면

$$\begin{aligned}
R_\Pi&=\bigcup_{B\in\Pi}(B\times B)\\
&=\{(1,1),(1,2),(2,1),(2,2),(3,3),(4,4),(4,5),(5,4),(5,5)\}.
\end{aligned}$$

동치류는 $[1]=[2]=\{1,2\}$, $[3]=\{3\}$, $[4]=[5]=\{4,5\}$이다. 따라서

$$X/R_\Pi=\{\{1,2\},\{3\},\{4,5\}\}=\Pi.$$

### 몫집합의 보편성 (Universal property of quotient sets)

함수 $f:X\to Y$가 동치류에서 상수라는 조건을 만족한다고 하자.

$$\forall x,y\in X,\ (xEy\to f(x)=f(y)).$$

그러면 유일한 함수 $\bar f:X/E\to Y$가 존재하여 $f=\bar f\circ\pi_E$를 만족한다. 실제로

$$\bar f([x]_E)=f(x)$$

로 정의할 수 있다. 주어진 조건은 대표원을 바꾸더라도 결과가 같다는 것을 보장하므로 $\bar f$는 잘 정의된다(well-defined). 몫사상 $\pi_E$의 전사성에 의해 $\bar f$는 유일하다.

특히 모든 함수 $f:X\to Y$는 다음과 같은 동치관계를 유도한다.

$$xE_f y\Leftrightarrow f(x)=f(y).$$

이때 동치류는 함수의 원상인 섬유(fiber)로서 $[x]_{E_f}=f^{-1}(\{f(x)\})$이다. $X/E_f$에서 $f(X)$로 가는 대응 $[x]_{E_f}\mapsto f(x)$는 전단사이다. 즉, 같은 출력에 대응하는 입력들을 하나의 동치류로 묶으면 함수의 치역과 일대일 대응하는 몫집합을 얻는다.

## 참고문헌

- Harris Kwong, *A Spiral Workbook for Discrete Mathematics*, [7.2 Properties of Relations](https://math.libretexts.org/Bookshelves/Combinatorics_and_Discrete_Mathematics/A_Spiral_Workbook_for_Discrete_Mathematics_%28Kwong%29/07%3A_Relations/7.02%3A_Properties_of_Relations).
- Jeremy Sylvestre, *Elementary Foundations: An Introduction to Topics in Discrete Mathematics*, [19 Partially Ordered Sets](https://math.libretexts.org/Bookshelves/Combinatorics_and_Discrete_Mathematics/Elementary_Foundations%3A_An_Introduction_to_Topics_in_Discrete_Mathematics_%28Sylvestre%29/19%3A_Partially_ordered_sets).
- Alan Doerr and Kenneth Levasseur, *Applied Discrete Structures*, [13.1 Posets Revisited](https://math.libretexts.org/Bookshelves/Combinatorics_and_Discrete_Mathematics/Applied_Discrete_Structures_%28Doerr_and_Levasseur%29/13%3A_Boolean_Algebra/13.01%3A_Posets_Revisited).
- Thomas W. Judson, *Abstract Algebra: Theory and Applications*, [1.2 Sets and Equivalence Relations](https://math.libretexts.org/Bookshelves/Abstract_and_Geometric_Algebra/Abstract_Algebra%3A_Theory_and_Applications_%28Judson%29/01%3A_Preliminaries/1.02%3A_Sets_and_Equivalence_Relations).
- Dana C. Ernst, *An Introduction to Proof via Inquiry-Based Learning*, [7.3 Partitions](https://math.libretexts.org/Bookshelves/Mathematical_Logic_and_Proof/An_Introduction_to_Proof_via_Inquiry-Based_Learning_%28Ernst%29/07%3A_New_Page/7.03%3A_New_Page).
