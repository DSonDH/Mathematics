# 순서집합과 순서수 (Ordered Sets and Ordinals)

앞서 정리한 관계, 함수, 기수의 개념을 바탕으로 순서구조를 다룬다. 부분순서의 기본 성질과 극대·극소, 최대·최소, 상계·하계, 하세 다이어그램은 [관계](set_theory_02_Relation.md)에서 이미 정의하였으므로 여기서는 필요한 정의만 요약하고, 순서동형·정렬집합·순서수의 비교와 연산을 중심으로 설명한다. 순서보존함수의 기본 개념은 [함수](set_theory_03_Function.md), 기수와의 비교는 [기수](set_theory_04_Cardinality.md)를 참조한다.

자연수는 $\mathbb N=\{1,2,3,\ldots\}$로 표기하고, $\mathbb N_0=\{0,1,2,\ldots\}$로 구분한다. 일반적인 순서집합의 순서는 $\le_P$, $\le_Q$ 등으로 표기하며 문맥이 분명할 때 첨자를 생략한다.

## 1. 부분순서와 전순서 (Partial and total orders)

### 부분순서집합

집합 $P$ 위의 이항관계 $\le$가 다음 세 성질을 만족하면 부분순서(partial order)라 한다.

$$
\begin{aligned}
&\forall x\in P\,(x\le x) &&\text{(반사성)},\\
&\forall x,y\in P\,((x\le y\land y\le x)\to x=y) &&\text{(반대칭성)},\\
&\forall x,y,z\in P\,((x\le y\land y\le z)\to x\le z) &&\text{(추이성)}.
\end{aligned}
$$

$(P,\le)$를 부분순서집합(partially ordered set, poset)이라 한다. 세 성질은 모든 해당 원소에 대해 충족되어야 한다. 다만 서로 다른 두 원소 사이에 반드시 순서관계가 존재해야 하는 것은 아니다.

엄격한 순서(strict order)는 $x<y\Leftrightarrow(x\le y\land x\ne y)$로 정의한다.

### 전순서집합과 비교가능성

부분순서집합 $(P,\le)$에서 두 원소 $x,y$가 $x\le y\lor y\le x$를 만족하면 비교 가능(comparable)하다고 한다. 모든 원소 쌍이 비교 가능하면 전순서(total order, linear order)이다.

$$\forall x,y\in P\,(x\le y\lor y\le x).$$

- 비교 불가능하다는 것은 두 대상의 차이를 판단할 수 없다는 뜻이 아니다. 주어진 순서관계에서 어느 방향으로도 두 원소의 순서가 성립하지 않는다는 뜻이다.

| 순서구조 | 분류 | 특징 |
|---|---|---|
| $(\mathbb R,\le)$ | 전순서 | 실수의 통상적인 대소관계 |
| $(\mathcal P(X),\subseteq)$ | 부분순서 | 일반적으로 비교 불가능한 집합이 존재 |
| $(\mathbb N,\mid)$ | 부분순서 | $a\mid b$는 $a$가 $b$의 약수라는 의미 |

예를 들어 $2$와 $3$은 약수관계에서 비교 불가능하다. 배수관계는 약수관계의 역관계이며 역시 부분순서이다.

### 부분집합에 유도되는 순서

$(P,\le_P)$와 $S\subseteq P$에 대해 $\le_S=\le_P\cap(S\times S)$로 정의하면 $(S,\le_S)$ 역시 부분순서집합이다. 이를 유도순서(induced order)라 한다.

### 사슬과 반사슬 (Chain and antichain)

- 사슬(chain, 쇄): 부분순서집합의 부분집합 중 유도순서가 전순서인 집합이다.
- 반사슬(antichain): 서로 다른 임의의 두 원소가 비교 불가능한 부분집합이다.

예를 들어 $(\mathcal P(\{1,2\}),\subseteq)$에서 $\{\varnothing,\{1\},\{1,2\}\}$는 사슬이고, $\{\{1\},\{2\}\}$는 반사슬이다.

## 2. 순서에 따른 원소와 경계

부분순서집합 $(P,\le)$의 부분집합 $S\subseteq P$를 생각한다. 극값과 경계의 차이를 명확하게 하기 위해 모든 개념을 같은 $S$에 대해 정의한다.

| 개념 | 조건 |
|---|---|
| 최소원소 (Least element) $m$ | $m\in S$이고 $\forall x\in S\,(m\le x)$ |
| 최대원소 (Greatest element) $M$ | $M\in S$이고 $\forall x\in S\,(x\le M)$ |
| 극소원소 (Minimal element) $m$ | $m\in S$이고 $\forall x\in S\,(x\le m\to x=m)$ |
| 극대원소 (Maximal element) $M$ | $M\in S$이고 $\forall x\in S\,(M\le x\to x=M)$ |
| 하계 (Lower bound) $l$ | $l\in P$이고 $\forall x\in S\,(l\le x)$ |
| 상계 (Upper bound) $u$ | $u\in P$이고 $\forall x\in S\,(x\le u)$ |

최소원소와 최대원소는 존재하면 유일하며, 각각 유일한 극소원소와 극대원소이다. 극소·극대원소는 여러 개 존재할 수 있다. 전순서에서는 극소와 최소, 극대와 최대가 각각 일치한다.

유한 비공집합인 부분순서집합은 적어도 하나의 극소원소와 극대원소를 가지지만 최소·최대원소를 반드시 갖지는 않는다. 무한 부분순서집합에서는 극소·극대원소도 존재하지 않을 수 있다.

### 유계성 (Boundedness)

$S\subseteq P$가 상계를 가지면 위로 유계(bounded above), 하계를 가지면 아래로 유계(bounded below)이다. 양쪽 조건을 만족하면 유계(bounded)라고 한다.

상계와 하계는 $S$의 원소가 아니라 주어진 전체 순서집합 $P$의 원소이어도 된다. 따라서 유계성은 기준이 되는 순서집합에 상대적이다.

### 상한과 하한 (Supremum and infimum)

상계들과 하계들의 집합을 각각

$$
\begin{aligned}
U_P(S)&=\{u\in P\mid\forall x\in S\,(x\le u)\},\\
L_P(S)&=\{l\in P\mid\forall x\in S\,(l\le x)\}
\end{aligned}
$$

로 정의한다.

- 상한(supremum, least upper bound): $\sup_P S=\min U_P(S)$이다.
- 하한(infimum, greatest lower bound): $\inf_P S=\max L_P(S)$이다.

예를 들어 $P=\mathbb R$이면 $S=[0,1)$의 상한은 $1$, 하한은 $0$이다. 최소원소는 $0$이지만 최대원소는 없다. $S=(0,1)$이면 최대·최소 및 극대·극소원소가 모두 존재하지 않지만 상한은 $1$, 하한은 $0$이다.

상한과 하한은 무한집합에만 사용되는 개념이 아니다. 예를 들어 유한집합족 $\{\{1\},\{2\}\}$의 상한은 포함순서 $(\mathcal P(\{1,2\}),\subseteq)$에서 $\{1,2\}$이고 하한은 $\varnothing$이다. 상한은 해당 집합족의 최대원소가 아니다.

### 상한의 존재와 완비성 (Existence of suprema and completeness)

상계가 존재하더라도 그중 최소인 원소가 존재한다는 보장은 없다. 예를 들어 유리수 순서에서

$$S=\{q\in\mathbb Q\mid 0<q,\ q^2<2\}$$

는 위로 유계이지만 $\mathbb Q$ 안에는 상한이 없다. 실수에서 상한은 $\sqrt2$이다.

실수의 상한 성질(least-upper-bound property)은 모든 비공집합이 위로 유계일 때 실수 안에 상한을 가진다는 명제이다. 이는 실수의 완비성(completeness)을 나타내는 중요한 성질이다. 정렬성(well-ordering)과는 다른 개념이다.

## 3. 절편과 절단 (Initial segments and cuts)

### 초기절편 (Initial segment)

전순서집합 $(P,\le)$의 부분집합 $D\subseteq P$가 다음 조건을 만족하면 초기절편 또는 하향닫힌 집합(downward-closed set)이라 한다.

$$\forall x,y\in P\,((x\in D\land y\le x)\to y\in D).$$

즉, $D$의 원소보다 작거나 같은 원소는 모두 $D$에 포함되어야 한다. 공집합과 $P$ 자체도 초기절편이다.

각 $a\in P$에 대해 $P_{<a}=\{x\in P\mid x<a\}$ 는 $a$를 경계로 하는 초기절편이다. 예를 들어 통상적인 순서에서

$$\mathbb R_{<0}=(-\infty,0),\qquad\mathbb N_{<3}=\{1,2\}.$$

일반 전순서에서 모든 초기절편이 어떤 원소 $a$에 의해 $P_{<a}$로 표현되는 것은 아니다. 정렬집합에서는 모든 진초기절편(proper initial segment)이 이러한 형태로 유일하게 표현된다는 사실을 이후에 증명한다.

### 절단 (Cut)

전순서집합 $P$의 두 비공집합 $L,U\subseteq P$가

$$
L\cap U=\varnothing,\quad L\cup U=P,\quad \forall l\in L, \forall u\in U,l<u
$$

를 만족하면 $(L,U)$를 순서절단(order cut)이라 한다. $L$은 하향닫혀 있고 $U$는 상향닫혀 있다. 예를 들어 $\mathbb R$에서 $L=(-\infty,0)$, $U=[0,\infty)$는 절단이다.

### 데데킨트 절단 (Dedekind cut)

실수의 구성에서는 유리수 집합의 부분집합 $L\subsetneq\mathbb Q$에 대해 다음 조건을 요구하는 데데킨트 절단을 사용한다.

1. $L\ne\varnothing$이다.
2. $L$은 하향닫혀 있다.
3. $L$에는 최대원소가 없다.

예를 들어 실수 $r$에 대응하는 절단은 $L_r=\{q\in\mathbb Q\mid q<r\}$이다. $\sqrt2$에 대응하는 절단은 유리수만으로 다음과 같이 정의할 수도 있다.

$$L=\{q\in\mathbb Q\mid q<0\lor q^2<2\}.$$

이러한 절단들을 포함관계로 순서화하여 실수의 순서구조와 완비성을 구성할 수 있다. 일반적인 순서절단의 정의와 실수 구성에 사용되는 데데킨트 절단의 정의는 구분한다.

## 4. 순서보존, 순서반영 및 순서동형

부분순서집합 $(P,\le_P)$와 $(Q,\le_Q)$ 사이의 함수 $f:P\to Q$를 생각한다.

### 순서보존사상 (Order-preserving map)

$$\forall x,y\in P\,(x\le_P y\to f(x)\le_Q f(y)).$$

즉, 입력 원소 사이에 성립하는 순서관계가 출력 원소 사이에서도 성립한다. 그러나 입력에서 비교 불가능한 두 원소가 출력에서는 비교 가능해질 수도 있으며, 서로 다른 입력이 동일한 출력으로 보내질 수도 있다.

### 순서반영 (Order reflection)

$$\forall x,y\in P\,(f(x)\le_Q f(y)\to x\le_P y).$$

이는 순서보존의 역방향에 해당한다.

### 순서매장 (Order embedding)

순서를 보존하면서 반영하는 함수이다.

$$\forall x,y\in P\,(x\le_P y\leftrightarrow f(x)\le_Q f(y)).$$

부분순서집합 사이의 순서매장은 자동으로 단사이다.

증명: $f(x)=f(y)$이면 $f(x)\le_Q f(y)$와 $f(y)\le_Q f(x)$가 동시에 성립한다. 순서반영에 의해 $x\le_P y$와 $y\le_P x$이다. 반대칭성에 의해 $x=y$이다.

따라서 순서매장은 $P$를 $Q$의 부분집합에 기존 순서구조를 변경하지 않고 삽입하는 사상이다.

### 순서동형사상 (Order isomorphism)

전단사 $f:P\to Q$가 다음 조건을 만족하면 순서동형사상이라 한다.

$$\forall x,y\in P\,(x\le_P y\leftrightarrow f(x)\le_Q f(y)).$$

즉, 전사인 순서매장이다. 순서동형은 다음 조건과 동치이다.

1. $f$는 전단사이다.
2. $f$와 $f^{-1}$가 모두 순서를 보존한다.

이러한 함수가 존재하면 $(P,\le_P)\cong(Q,\le_Q)$라고 한다. 원소 자체가 다르더라도 순서구조가 동일하다는 의미이다.

### 순서보존 전단사만으로 충분하지 않은 이유

$P=\{a,b\}$에는 등호관계만 순서로 주어져 두 원소가 비교 불가능하고, $Q=\{1,2\}$에는 통상적인 순서가 주어져 있다고 하자.

$$f(a)=1,\qquad f(b)=2.$$

$f$는 전단사이자 순서보존사상이다. $P$에서 성립하는 순서관계는 $a\le_P a$, $b\le_P b$뿐이므로 순서보존 조건이 충족된다.

그러나 $1\le_Q2$임에도 $a\le_P b$가 성립하지 않는다. 따라서 순서반영 조건이 성립하지 않으며 순서동형이 아니다.

반면 정의역과 공역이 모두 전순서집합일 때는 순서보존 전단사가 자동으로 순서동형이다. 실제로 $f(x)\le_Q f(y)$인데 $x\not\le_P y$라면 전순서에 의해 $y<x$이다. 순서보존성과 단사성으로 $f(y)<_Q f(x)$를 얻어 모순이다.

## 5. 정렬집합 (Well-ordered sets)

### 정렬의 정의

전순서집합 $(W,\le)$의 모든 비공집합인 부분집합이 최소원소를 가지면 정렬집합(정순서집합, well-ordered set)이라 한다.

$$\forall S\subseteq W\,\left(S\ne\varnothing\to\exists m\in S\,\forall x\in S\,(m\le x)\right).$$

단순히 $W$ 자체에 최소원소가 존재한다는 조건보다 훨씬 강하다. 위 조건을 부분순서에서 요구해도 정렬이 된다. 두 원소를 포함하는 부분집합 $\{x,y\}$에 최소원소가 있으려면 $x,y$가 비교 가능해야 하기 때문이다.

| 순서집합 | 정렬 여부 | 이유 |
|---|---|---|
| 공집합 | O | 비공집합인 부분집합이 없다. |
| 유한 전순서집합 | O | 비공집합인 모든 부분집합에 최소원소가 존재한다. |
| $(\mathbb N,\le)$ | O | 자연수의 정렬원리 |
| $(\mathbb Z,\le)$ | X | 정수 집합 자체에 최소원소가 없다. |
| $([0,1],\le)$ | X | 부분집합 $(0,1]$에 최소원소가 없다. |
| $(\mathbb R,\le)$ | X | 예를 들어 $(0,\infty)$에 최소원소가 없다. |

정렬은 주어진 순서관계의 성질이다. 같은 집합이라도 순서가 달라지면 정렬 여부가 달라질 수 있다. 예를 들어 정수 집합은 통상적인 순서에서는 정렬집합이 아니지만 $\mathbb N$과의 전단사를 이용하여 새로운 정렬을 정의할 수 있다.

### 정렬집합의 초기절편

**정리 1.** 정렬집합 $W$의 임의의 진초기절편 $D\subsetneq W$에 대해 유일한 $a\in W$가 존재하여 $D=W_{<a}$이다.

증명: $W\setminus D\ne\varnothing$이므로 정렬성에 의해 $a=\min(W\setminus D)$가 존재한다.

- $x<a$라면 $x\notin W\setminus D$이다. 그렇지 않으면 $a$가 $W\setminus D$의 최소원소라는 사실에 모순된다. 따라서 $x\in D$이다.
- $x\in D$이고 $a\le x$라면 초기절편의 정의에 의해 $a\in D$이다. 이는 $a\in W\setminus D$에 모순되므로 $x<a$이다.

따라서 $D=W_{<a}$이다. $a$는 여집합의 최소원소이므로 유일하다.

### 정렬정리 (Well-ordering theorem)

모든 집합에는 그 집합을 정렬집합으로 만드는 어떤 순서관계가 존재한다는 정리이다. ZF 집합론에서 정렬정리는 선택공리와 동치이다.

예를 들어 실수도 ZFC에서는 어떤 정렬을 가질 수 있지만, 그것이 실수의 통상적인 대소관계라는 뜻은 아니다.

### 정렬성과 무한 하강수열

정렬집합에서는 다음과 같은 무한 하강수열이 존재할 수 없다.

$$x_0>x_1>x_2>\cdots.$$

만약 존재한다면 집합 $\{x_n\mid n\in\mathbb N_0\}$의 최소원소 $x_k$가 있어야 하지만 $x_{k+1}<x_k$라는 모순이 발생한다. 역방향은 ZFC에서 성립하며, 일반적인 집합에서는 종속선택공리(dependent choice) 등의 선택 원리가 관련된다.

## 6. 순서형과 순서수 (Order types and ordinal numbers)

### 순서형

순서형(order type)은 순서동형으로 동일시되는 순서구조를 나타낸다. 일반적인 전순서집합도 순서형을 갖지만, 모든 순서형을 순서수로 표현할 수 있는 것은 아니다.

순서수(ordinal number, 서수)는 **정렬집합의 순서형**을 대표하는 수학적 대상이다. 정렬집합 $W$의 순서수를 $\operatorname{otp}(W)$ 또는 $\operatorname{ord}(W)$로 표기한다.

**정리 2 (순서수 표현정리).** 모든 정렬집합은 유일한 순서수와 순서동형이다. 즉, 어떤 유일한 순서수 $\alpha$가 존재하여 $(W,\le)\cong(\alpha,\le)$이다.

이는 순서수와 정렬집합의 순서형 사이의 기본 정리이다. 순서수는 단순히 원소의 개수가 아니라, 원소들이 정렬된 구조를 나타낸다.

### 폰 노이만 순서수 (Von Neumann ordinals)

집합론에서는 순서수 자체를 집합으로 구성한다. 집합 $\alpha$가 추이집합(transitive set), 즉

$$\forall x\in\alpha\,(x\subseteq\alpha)$$

이고, 소속관계 $\in$에 의해 엄격하게 정렬되면 순서수라고 한다.

유한순서수는 다음과 같이 구성된다.

$$
\begin{aligned}
0&=\varnothing,\\
1&=\{0\},\\
2&=\{0,1\},\\
3&=\{0,1,2\}.
\end{aligned}
$$

일반적으로 순서수의 후속자(successor)는

$$S(\alpha)=\alpha\cup\{\alpha\}=\alpha+1$$

이다. 순서수는 자신보다 작은 모든 순서수의 집합이다.

$$\alpha=\{\beta\mid\beta<\alpha\}.$$

따라서 순서수는 소속관계와 순서관계가 다음과 같이 일치한다.

$$
\begin{aligned}
\alpha<\beta&\Leftrightarrow\alpha\in\beta,\\
\alpha\le\beta&\Leftrightarrow\alpha\subseteq\beta.
\end{aligned}
$$

### 유한순서수와 초한순서수

- 유한순서수(finite ordinal): $0,1,2,\ldots$이다.
- 초한순서수(transfinite ordinal): 유한하지 않은 순서수이다.
- $\omega$: 가장 작은 무한순서수이며 $\omega=\{0,1,2,\ldots\}$이다.

$(\mathbb N,\le)$와 $(\mathbb N_0,\le)$는 모두 순서형 $\omega$를 갖는다.

### 후속순서수와 극한순서수

순서수는 다음 세 종류로 구분된다.

1. 영순서수 $0$이다.
2. 후속순서수(successor ordinal): 어떤 순서수 $\alpha$의 후속자 $\alpha+1$이다. 순서집합으로서 최대원소 $\alpha$를 갖는다.
3. 극한순서수(limit ordinal): $0$이 아니고 후속순서수가 아닌 순서수이다. 최대원소가 없다.

예를 들어 $\omega$는 극한순서수이고 $\omega+1$은 후속순서수이다. $\lambda$가 극한순서수이면 $\lambda=\sup_{\beta<\lambda}\beta=\bigcup_{\beta<\lambda}\beta$이다.

### 순서수 표현정리의 증명 개요

정렬집합 $W$의 각 원소 $w$에 대해 그 앞에 있는 부분의 순서형을 부여한다. 엄밀하게는 정렬에 대한 재귀정리를 적용하여 다음 함수를 구성한다.

$$F(w)=\{F(v)\mid v<w\}.$$

초한귀납법으로 각 $F(w)$가 순서수이고 $F$가 순서를 보존하고 반영함을 증명할 수 있다. 따라서 $F(W)$는 순서수로 이루어진 추이집합이며 $\in$에 의해 정렬된다. 즉, $F(W)$ 자체가 순서수 $\alpha$이고 $F$는 $W$에서 $\alpha$로의 순서동형이다.

유일성은 서로 다른 두 순서수가 순서동형일 수 없다는 사실을 이용한다. 이를 위해서는 정렬집합의 순서동형의 유일성과 순서수 비교정리가 필요하다. 위 설명은 정리의 핵심 구성에 대한 증명 개요이며, 정식 증명에는 정렬재귀정리 및 치환공리가 사용된다.

## 7. 순서수의 비교 (Comparison of ordinals)

### 정렬집합 비교정리

두 정렬집합 $A,B$에 대해 다음 중 정확히 하나가 성립한다.

1. $A\cong B$이다.
2. $A$가 $B$의 진초기절편과 순서동형이다.
3. $B$가 $A$의 진초기절편과 순서동형이다.

정렬집합의 처음부터 순서대로 원소를 대응시키는 정렬재귀를 통해 이 정리를 증명할 수 있다. 두 집합의 최소원소를 대응시키고, 이후 각 단계에서 이전에 대응시키지 않은 최소원소를 대응시킨다. 어느 한쪽이 먼저 모두 소진되면 그 집합은 다른 쪽의 진초기절편과 순서동형이다.

$\operatorname{otp}(A)=\alpha$, $\operatorname{otp}(B)=\beta$이면

$$\alpha<\beta\Leftrightarrow A\text{가 }B\text{의 진초기절편과 순서동형이다}.$$

등호를 포함하려면 $\alpha\le\beta\Leftrightarrow(\alpha<\beta\lor\alpha=\beta)$이다. 진초기절편과 순서동형이라는 조건은 그 자체로 엄격한 대소관계를 나타낸다.

### 순서수와 기수의 차이

기수는 전단사로 크기를 비교하지만 순서수는 순서구조까지 비교한다.

| 비교 대상 | 기수 | 순서수 |
|---|---|---|
| 동일성의 기준 | 전단사 | 순서동형 |
| 자연수의 무한한 크기 또는 순서형 | $\aleph_0$ | $\omega$ |
| 새 원소 하나를 맨 뒤에 추가 | $\aleph_0+1=\aleph_0$ | $\omega+1>\omega$ |

예를 들어 $\omega$와 $\omega+1$은 기수가 같다. 그러나 $\omega+1$에는 최대원소가 있고 $\omega$에는 최대원소가 없으므로 순서동형이 아니다.

ZFC에서 기수는 초기순서수(initial ordinal)로 표현할 수 있다. 어떤 기수 $\kappa$의 초기순서수는 그 기수와 등기수인 순서수 중 최소인 순서수이다. $\aleph_0$를 초기순서수로 표현하면 $\omega$이다. 이는 기수 연산과 순서수 연산이 같은 연산이라는 뜻은 아니다.

## 8. 순서수의 덧셈 (Ordinal addition)

### 정의: 순서합 (Ordered sum)

$\operatorname{otp}(A)=\alpha$, $\operatorname{otp}(B)=\beta$인 정렬집합 $A,B$를 생각한다.

두 집합의 서로소 합집합

$$C=(\{0\}\times A)\cup(\{1\}\times B)$$

에 다음과 같이 순서를 부여한다.

- 각 블록 내부에서는 원래 순서를 유지한다.
- $A$ 블록의 모든 원소는 $B$ 블록의 모든 원소보다 작다.

이렇게 정의한 정렬집합을 순서합이라 하며

$$\alpha+\beta=\operatorname{otp}(C)$$

로 정의한다. 단순한 합집합만으로는 순서수의 합을 정의할 수 없다. 합집합에 부여하는 순서가 핵심이다.

이 순서가 정렬인 이유는 다음과 같다. 임의의 비공집합 $S\subseteq C$가 $A$ 블록의 원소를 포함한다면 그 블록에 속하는 $S$의 원소들 중 최소원소가 $S$ 전체의 최소원소이다. 그렇지 않다면 $S$는 $B$ 블록 안에 있으므로 $B$의 정렬성에 의해 최소원소를 갖는다.

### 예제: $1+\omega$와 $\omega+1$

$1+\omega$는 하나의 원소를 자연수의 앞에 추가한 순서형이다. 이를 $\{\star\}\sqcup\mathbb N_0$로 표현하면

$$\star<0<1<2<\cdots.$$

함수 $h(\star)=0$, $h(n)=n+1$은 이 정렬집합에서 $\mathbb N_0$로의 순서동형이므로 $1+\omega=\omega$이다.

반면 $\omega+1$에서는 모든 자연수보다 큰 원소 $\star$가 추가된다. 따라서 최대원소가 존재하므로 $\omega$와 순서동형이 아니다.

$$1+\omega=\omega<\omega+1.$$

이것은 순서수의 덧셈이 일반적으로 교환법칙을 만족하지 않는다는 반례이다.

### 덧셈의 재귀적 정의

초한재귀(transfinite recursion)를 이용하면 덧셈을 다음과 같이 정의할 수도 있다.

$$
\begin{aligned}
\alpha+0&=\alpha,\\
\alpha+(\beta+1)&=(\alpha+\beta)+1,\\
\alpha+\lambda&=\sup_{\beta<\lambda}(\alpha+\beta)\qquad(\lambda\text{는 극한순서수}).
\end{aligned}
$$

이는 순서합을 이용한 정의와 동치이다. 예를 들어

$$1+\omega=\sup_{n<\omega}(1+n)=\omega.$$

## 9. 순서수의 곱셈 (Ordinal multiplication)

### 정의: 순서곱 (Ordered product)

$\operatorname{otp}(A)=\alpha$, $\operatorname{otp}(B)=\beta$인 정렬집합에 대해 $\alpha\beta$는 **순서형 $\alpha$를 갖는 블록을 순서형 $\beta$에 따라 연결한 순서형**이다.

이를 $A\times B$에서 다음 순서로 구현할 수 있다.

$$
(a_1,b_1)<_{\mathrm{prod}}(a_2,b_2)
\Leftrightarrow
b_1<_B b_2\lor(b_1=b_2\land a_1<_A a_2).
$$

즉, 두 번째 성분 $b$를 우선 비교하고 같은 블록 안에서는 첫 번째 성분 $a$를 비교한다.

$$\alpha\beta=\operatorname{otp}(A\times B,<_{\mathrm{prod}}).$$

동일하게 $B\times A$에서 첫 번째 성분을 우선 비교하는 사전식 순서(lexicographic order)를 사용해도 된다. 두 표현은 성분 교환을 통해 순서동형이다. 따라서 $A\times B$인지 $B\times A$인지 자체가 중요한 것이 아니라 어떤 성분을 우선 비교하는지가 중요하다.

이 순서가 정렬임을 확인할 수 있다. 임의의 비공집합 $S\subseteq A\times B$에 대해 두 번째 성분들의 집합 $\pi_2(S)$는 비공집합이므로 $b_0=\min\pi_2(S)$가 존재한다. 또한 $\{a\in A\mid(a,b_0)\in S\}$가 비공집합이므로 그 최소원소 $a_0$가 존재한다. 곱 순서의 정의상 $(a_0,b_0)$가 $S$의 최소원소이다.

### 예제: $2\omega$와 $\omega2$

$2\omega$는 두 원소의 블록을 $\omega$개 연결한 순서형이다.

$$
(0,0),(1,0),(0,1),(1,1),(0,2),(1,2),\ldots
$$

여기서 순서쌍 $(a,b)$는 $a\in\{0,1\}$, $b\in\mathbb N_0$이며 $b$를 우선 비교한다. 함수 $h(a,b)=2b+a$는 자연수 $\mathbb N_0$로의 순서동형이다. 따라서 $2\omega=\omega$이다.

$\omega2$는 자연수 순서형의 블록이 두 개 연속되는 형태이다.

$$\omega2=\omega+\omega.$$

첫 번째 블록 전체보다 뒤에 두 번째 블록이 배치된다. 두 번째 블록의 첫 원소는 무한히 많은 선행 원소를 가지지만, $\omega$의 각 원소는 유한한 선행 원소만 가진다. 그러므로 $\omega2\ne\omega$이다.

결론적으로

$$2\omega=\omega<\omega2=\omega+\omega.$$

### 곱셈의 재귀적 정의

$$
\begin{aligned}
\alpha\cdot0&=0,\\
\alpha(\beta+1)&=\alpha\beta+\alpha,\\
\alpha\lambda&=\sup_{\beta<\lambda}(\alpha\beta)\qquad(\lambda\text{는 극한순서수}).
\end{aligned}
$$

예를 들어 $2\omega=\sup_{n<\omega}(2n)=\omega$이다.

## 10. 순서수 연산의 성질

순서수 연산에서는 유한 자연수의 연산법칙과 달리 성립 방향이 중요하다.

### 결합법칙, 항등원 및 분배법칙

모든 순서수 $\alpha,\beta,\gamma$에 대해 다음이 성립한다.

$$
\begin{aligned}
(\alpha+\beta)+\gamma&=\alpha+(\beta+\gamma),\\
(\alpha\beta)\gamma&=\alpha(\beta\gamma),\\
\alpha+0&=0+\alpha=\alpha,\\
\alpha\cdot1&=1\cdot\alpha=\alpha,\\
\alpha\cdot0&=0\cdot\alpha=0,\\
\alpha(\beta+\gamma)&=\alpha\beta+\alpha\gamma.
\end{aligned}
$$

덧셈의 결합법칙은 세 블록을 동일한 순서로 연결하는 데 불과하므로 성립한다. 곱셈의 결합법칙은 삼중 곱의 우선 비교 순서가 동일하다는 사실에서 따른다. 왼쪽 분배법칙은 $\beta+\gamma$개의 $\alpha$ 블록을 앞의 $\beta$개 블록과 뒤의 $\gamma$개 블록으로 분리하면 성립한다.

반면 오른쪽 분배법칙

$$(\beta+\gamma)\alpha=\beta\alpha+\gamma\alpha$$

는 일반적으로 성립하지 않는다. 반례로 $\beta=\gamma=1$, $\alpha=\omega$를 대입하면

$$(1+1)\omega=2\omega=\omega\ne\omega+\omega=1\omega+1\omega.$$

교환법칙도 일반적으로 성립하지 않지만, 모든 순서수 쌍에 대해 서로 다르다는 뜻은 아니다.

### 순서수의 단조성

$\alpha<\beta$라고 가정한다. 각각의 연산에 대해 변화하는 인수가 어느 위치인지 구별해야 한다.

| 명제 | 성립 여부 |
|---|---|
| $\gamma+\alpha<\gamma+\beta$ | 항상 성립 |
| $\alpha+\gamma<\beta+\gamma$ | 일반적으로 성립하지 않음 |
| $\gamma\alpha<\gamma\beta$ | $\gamma>0$이면 성립 |
| $\alpha\gamma<\beta\gamma$ | 일반적으로 성립하지 않음 |

첫 번째 명제는 $\alpha<\beta$이면 $\alpha$가 $\beta$의 진초기절편이므로, 앞에 동일한 $\gamma$ 블록을 추가해도 $\gamma+\alpha$가 $\gamma+\beta$의 진초기절편이 되기 때문에 성립한다.

세 번째 명제 역시 $\gamma>0$이면 $\gamma\alpha$가 $\gamma\beta$의 진초기절편이 되기 때문에 성립한다. $\gamma=0$이면 양변이 모두 $0$이므로 엄격한 부등식은 성립하지 않는다.

두 번째와 네 번째 명제에는 다음 반례가 있다.

$$
\begin{aligned}
1&<2, &1+\omega&=2+\omega=\omega,\\
1&<2, &1\omega&=2\omega=\omega.
\end{aligned}
$$

엄격한 증가가 아니더라도 약한 단조성은 성립한다.

$$
\begin{aligned}
\alpha\le\beta&\Rightarrow\alpha+\gamma\le\beta+\gamma,\\
\alpha\le\beta&\Rightarrow\alpha\gamma\le\beta\gamma.
\end{aligned}
$$

이는 작은 순서형을 큰 순서형에 순서매장하고, 덧셈에서는 끝에 붙이는 블록을 동일하게 유지하며, 곱셈에서는 각 블록마다 같은 순서매장을 적용하여 증명할 수 있다. 순서수 사이에 순서매장이 존재하면 작은 쪽의 순서수는 큰 쪽 이하이다. 실제로 순서매장 $f:\xi\to\eta$는 초한귀납법에 의해 각 $t<\xi$에서 $f(t)\ge t$를 만족하므로 $\xi\le\eta$이다.

### 소거법칙 (Cancellation)

오른쪽 인수에 대한 엄격한 단조성을 이용하면

$$
\begin{aligned}
\gamma+\alpha=\gamma+\beta&\Rightarrow\alpha=\beta,\\
\gamma\alpha=\gamma\beta,\ \gamma>0&\Rightarrow\alpha=\beta.
\end{aligned}
$$

첫 번째 증명: 만약 $\alpha\ne\beta$이면 순서수의 전순서에 의해 $\alpha<\beta$ 또는 $\beta<\alpha$이다. 어느 경우든 $\gamma+\alpha\ne\gamma+\beta$가 되므로 모순이다. 두 번째도 같은 방식으로 증명한다.

반대로 공통된 오른쪽 항을 소거하는 법칙은 일반적으로 성립하지 않는다.

$$
\begin{aligned}
1+\omega&=2+\omega,\qquad 1\ne2,\\
1\omega&=2\omega,\qquad 1\ne2.
\end{aligned}
$$

## 11. 초한귀납법과 순서수의 거듭제곱 (보충)

### 초한귀납법 (Transfinite induction)

순서수 $\theta$와 술어 $P$에 대해 모든 $\alpha<\theta$에서

$$\left(\forall\beta<\alpha\,P(\beta)\right)\to P(\alpha)$$

가 성립한다면 모든 $\alpha<\theta$에서 $P(\alpha)$가 성립한다.

증명: 반례가 존재한다고 가정하면 정렬성에 의해 반례들 중 최소인 $\delta<\theta$가 존재한다. 따라서 모든 $\beta<\delta$에서 $P(\beta)$가 참이다. 가정에 의해 $P(\delta)$도 참이므로 모순이다.

일반 귀납법은 자연수의 정렬성에 기초한 특수한 형태이다. 초한재귀는 순서수의 각 단계에서 이전 단계의 값들로 새로운 값을 정의하는 방법이며, 앞서 본 순서수 연산의 재귀 정의에 사용된다.

### 순서수의 거듭제곱

양의 순서수 $\alpha>0$에 대해

$$
\begin{aligned}
\alpha^0&=1,\\
\alpha^{\beta+1}&=\alpha^\beta\alpha,\\
\alpha^\lambda&=\sup_{\beta<\lambda}\alpha^\beta\qquad(\lambda\text{는 극한순서수})
\end{aligned}
$$

로 정의한다. 밑이 $0$인 경우는 별도로 $0^0=1$, 양의 지수에서는 $0^\beta=0$으로 정한다.

이 정의는 기수의 거듭제곱과 다르다. 예를 들어 순서수에서

$$2^\omega=\sup_{n<\omega}2^n=\omega$$

이지만, 기수에서

$$2^{\aleph_0}=\mathfrak c>\aleph_0$$

이다. 기수의 거듭제곱은 함수집합의 크기를 의미하고 순서수의 거듭제곱은 정렬구조의 초한재귀적 연산이라는 차이가 있다.

## 12. 연습문제 및 풀이

### 문제 1

실수의 통상적인 순서에서 $S=\{1/n\mid n\in\mathbb N\}$의 최대·최소·상한·하한을 구한다.

**풀이.** 모든 $n\ge1$에서 $1/n\le1$이고 $1\in S$이므로 $\max S=\sup S=1$이다. 임의의 $1/n\in S$에 대해 $1/(n+1)<1/n$이므로 최소원소는 없다. $0$은 하계이고 임의의 양수 $\varepsilon>0$에 대해 아르키메데스 성질로 $1/n<\varepsilon$인 자연수 $n$이 존재한다. 따라서 양수는 하계가 될 수 없으므로 $\inf S=0$이다. 전순서이므로 극소원소도 존재하지 않고 극대원소는 $1$이다.

### 문제 2

$([0,1],\le)$가 정렬집합이 아님을 설명한다.

**풀이.** 부분집합 $(0,1]$을 생각한다. 임의의 $x\in(0,1]$에 대해 $x/2\in(0,1]$이고 $x/2<x$이다. 그러므로 이 부분집합에는 최소원소가 존재하지 않는다. $[0,1]$ 자체가 최소원소 $0$을 갖더라도 정렬집합은 아니다.

### 문제 3

모든 순서수에 대해 다음 명제가 성립하는지 판정한다.

$$
\begin{aligned}
\beta+\alpha=\gamma+\alpha&\Rightarrow\beta=\gamma,\\
\alpha\gamma=\beta\gamma&\Rightarrow\alpha=\beta.
\end{aligned}
$$

**풀이.** 두 명제 모두 일반적으로 거짓이다. 첫째에서 $\alpha=\omega$, $\beta=1$, $\gamma=2$이면 $1+\omega=2+\omega$이지만 $1\ne2$이다. 둘째에서 $\gamma=\omega$, $\alpha=1$, $\beta=2$이면 $1\omega=2\omega$이지만 $1\ne2$이다.

### 문제 4

$\alpha<\beta$일 때 다음 네 명제의 성립 여부를 판정한다.

$$
\begin{aligned}
\text{(a)}\quad &\gamma+\alpha<\gamma+\beta,\\
\text{(b)}\quad &\alpha+\gamma<\beta+\gamma,\\
\text{(c)}\quad &\gamma\alpha<\gamma\beta,\\
\text{(d)}\quad &\alpha\gamma<\beta\gamma.
\end{aligned}
$$

**풀이.**

- (a)는 참이다. 덧셈의 두 번째 인수에 대한 엄격한 증가성 때문이다.
- (b)는 거짓이다. $\alpha=1,\beta=2,\gamma=\omega$이면 양변이 모두 $\omega$이다.
- (c)는 $\gamma>0$이라는 조건이 있으면 참이다. 조건이 없으면 $\gamma=0$이 반례이므로 거짓이다.
- (d)는 거짓이다. $\alpha=1,\beta=2,\gamma=\omega$이면 양변이 모두 $\omega$이다.

### 문제 5

순서보존 전단사가 순서동형일 필요충분조건을 설명한다.

**풀이.** 그 역함수도 순서를 보존해야 한다. 이는 원래 함수가 순서를 반영한다는 조건과 동치이다. 전순서집합 사이의 순서보존 전단사는 자동으로 이 조건을 만족하지만, 일반적인 부분순서집합에서는 별도로 확인해야 한다.

## 참고문헌

- Stanford University, [Math 161 Lecture Notes: Well-Ordered Sets and Ordinals](https://web.stanford.edu/class/math161/Ordinals.pdf), 정렬집합의 순서수 표현정리.
- George M. Bergman, [§4.5 Well-ordered sets and ordinals](https://math.berkeley.edu/~gbergman/245/2.4/Ch.4.pdf), 초기절편과 정렬집합의 비교.
- MIT OpenCourseWare, [The Ordinals (Part II)](https://ocw.mit.edu/courses/24-118-paradox-and-infinity-spring-2019/b2cc4a2fa4d16fb4042f0231dcb29acf_MIT24_118S19_LecNote4.pdf), 순서수의 구성 및 연산.
- University of Chicago, [Transfinite Combinatorics, Lecture 1](https://people.cs.uchicago.edu/~laci/REU07/t1.pdf), 순서수 산술과 정렬정리.
- [Ordinal Arithmetic: Algorithms and Mechanization](https://www.ccs.neu.edu/home/pete/pub/ordinal-arithmetic-algs-mech.pdf), 순서수 연산의 단조성 및 분배법칙.
- Stanford Encyclopedia of Philosophy, [Set Theory](https://plato.stanford.edu/entries/set-theory/), 초한순서수와 기수 이론.
