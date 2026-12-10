# 집합의 분류와 기수 (Classification of Sets and Cardinality)

자연수 집합을 $\mathbb N=\{1,2,3,\ldots\}$, 음이 아닌 정수 집합을 $\mathbb N_0=\{0,1,2,\ldots\}$로 표기한다. 기본적으로 선택공리(Axiom of Choice, AC)를 포함한 ZFC 집합론을 전제하며, 선택공리와 관련된 정리는 별도로 표시한다.

## 1. 등기수 관계 (Equinumerosity)

두 집합 $A,B$ 사이에 전단사 $f:A\to B$가 존재하면 두 집합은 **등기수(equinumerous)** 라고 한다. 다음과 같이 표기한다.

$$A\approx B\Leftrightarrow\exists\text{ 전단사 }f:A\to B.$$

$A\sim B$로 표기하기도 한다. 등기수 관계는 집합의 원소나 구조가 동일하다는 뜻이 아니라, 원소들 사이의 일대일 대응이 가능하다는 뜻이다.

등기수 관계가 동치관계인 이유는 다음과 같다.

- 반사성: 항등함수 $\text{id}_A:A\to A$가 전단사이므로 $A\approx A$이다.
- 대칭성: 전단사 $f:A\to B$의 역함수 $f^{-1}:B\to A$도 전단사이므로 $A\approx B\Rightarrow B\approx A$이다.
- 추이성: 전단사 $f:A\to B$, $g:B\to C$의 합성 $g\circ f:A\to C$도 전단사이므로 $A\approx B\land B\approx C\Rightarrow A\approx C$이다.

>**참고: 진부분집합과 기수의 관계**
>
>모든 집합에 대해 다음이 성립한다. $B\subseteq A\Rightarrow |B|\leq|A|$
>
>그러나 $B\subsetneq A\Rightarrow |B|<|A|$ 는 유한집합에서는 성립하지만 무한집합에서는 일반적으로 성립하지 않는다.
>
>예를 들어, $A=\{1,2,3,4,\ldots\},\quad B=\{2,4,6,8,\ldots\}$ 이면 $B\subsetneq A$이지만,  
>$g:A\to B,\quad g(n)=2n$ 은 전단사이다.
>
>따라서 $|A|=|B|=\aleph_0$ 이다. $B$의 기수가 더 큰 것이 아니라 두 집합의 기수가 같은 것이다.


## 2. 유한집합과 무한집합 (Finite and infinite sets)

### 정의

$n\in\mathbb N_0$에 대해 $[n]=\{1,\ldots,n\}$이라 하며 $[0]=\varnothing$로 정의한다.

- 유한집합(finite set): 어떤 $n\in\mathbb N_0$에 대해 $A\approx[n]$인 집합이다.
- 무한집합(infinite set): 유한집합이 아닌 집합이다.

**유한집합의 원소 개수**: 유한집합 $A$에 대하여 $A\approx[n]$인 $n\in\mathbb N_0$는 유일하다. 실제로 $A\approx[m]$도 성립하면 $[n]\approx[m]$이다. 만약 $n<m$이면 비둘기집 원리에 의해 $[m]$에서 $[n]$으로 가는 단사가 존재할 수 없고, $m<n$인 경우도 마찬가지다. 따라서 $m=n$이다.

이 유일한 $n$을 $A$의 원소 개수라 하고 $|A|=n$으로 표기한다. $\#A$와 $\operatorname{card}(A)$도 같은 값을 나타내는 표기이며, 여기서는 $|A|$를 사용한다. 예를 들어 $|\varnothing|=0$이고, $\{2,2,5\}=\{2,5\}$이므로 $|\{2,2,5\}|=2$이다.

### 데데킨트 무한집합 (Dedekind-infinite set)

집합 $A$가 자신의 어떤 진부분집합과 등기수이면 데데킨트 무한집합이라고 한다.

$$\exists B\subsetneq A\,(A\approx B).$$

이는 다음 조건과 동치이다.

$$\exists f:A\to A\,(f\text{는 단사이고 전사가 아니다}).$$

증명: 전단사 $g:A\to B$가 존재하고 $B\subsetneq A$이면 공역을 $A$로 확장한 함수는 단사이지만 전사는 아니다. 반대로 단사이면서 전사가 아닌 $f:A\to A$가 존재하면 $f(A)\subsetneq A$이고, 공역을 $f(A)$로 축소한 함수는 전단사이므로 $A\approx f(A)$이다.

단순히 전단사 $A\to A$가 존재하는지는 유한·무한의 구분 기준이 될 수 없다. 모든 집합은 항등함수를 갖기 때문이다.

**정리.** ZFC에서는 무한집합과 데데킨트 무한집합이 일치한다.

유한집합에서는 비둘기집 원리(pigeonhole principle)에 의해 자기 자신에서 자기 자신으로 가는 모든 단사가 전사이다. 반대로 무한집합 $A$에서는 선택공리를 이용해 서로 다른 원소들의 수열 $(a_n)_{n\in\mathbb N}$을 선택할 수 있다. 다음 함수를 정의한다.

$$
f(a)=
\begin{cases}
a_{n+1}&a=a_n,\quad n\in\mathbb N,\\
a&a\notin\{a_n\mid n\in\mathbb N\}.
\end{cases}
$$

이 함수는 단사이며 $f(A)=A\setminus\{a_1\}$이므로 전사가 아니다. 따라서 $A$는 데데킨트 무한집합이다. 선택공리를 제외한 ZF에서는 무한이면서 데데킨트 유한인 집합의 존재를 배제할 수 없다.

### 예제: 자연수 집합

$f:\mathbb N\to\mathbb N\setminus\{1\}$을 $f(n)=n+1$로 정의하면 역함수는 $f^{-1}(m)=m-1$이다. 따라서 자연수 집합은 자신과 등기수인 진부분집합을 갖는다.

### 예제: 실수 집합과 열린구간

다음 함수들은 서로 역함수이다.

$$
\begin{aligned}
f:(0,1)&\to\mathbb R,\qquad f(x)=\tan\left(\pi x-\frac{\pi}{2}\right),\\
g:\mathbb R&\to(0,1),\qquad g(y)=\frac12+\frac1\pi\arctan y.
\end{aligned}
$$

$x\in(0,1)$에서 $\pi x-\pi/2\in(-\pi/2,\pi/2)$이므로 $g(f(x))=x$이다. 모든 $y\in\mathbb R$에 대해 $\arctan y\in(-\pi/2,\pi/2)$이고 $f(g(y))=y$이다.

따라서 $(0,1)\approx\mathbb R$이다. $(0,1)$은 $\mathbb R$의 진부분집합이므로 $\mathbb R$은 데데킨트 무한집합이다.

### 유한집합과 무한집합의 기본 정리

1. 공집합은 유한집합이고 원소 개수는 $0$이다.
2. 유한집합의 모든 부분집합은 유한집합이다.
3. 무한집합을 부분집합으로 포함하는 집합은 무한집합이다.
4. 두 집합이 등기수이면 둘 다 유한이거나 둘 다 무한이다.
5. 유한집합들의 유한합집합은 유한집합이다.
6. 무한집합 $A$에서 유한 부분집합 $B$를 제거하면 $A\setminus B$는 무한집합이다.

6번 증명: $A\setminus B$가 유한이라고 가정하면 $A=(A\setminus B)\cup B$는 두 유한집합의 합집합이므로 유한이다. 이는 가정과 모순이다.

## 3. 가산집합과 비가산집합 (Countable and uncountable sets)

### 정의 및 용어

| 분류 | 영어 | 정의 |
|---|---|---|
| 유한집합 | Finite set | 어떤 $n\in\mathbb N_0$에 대해 $A\approx[n]$ |
| 가산무한집합, 가부번집합 | Countably infinite set, denumerable set | $A\approx\mathbb N$ |
| 가산집합 | Countable set, at most countable set | 유한집합 또는 가산무한집합 |
| 비가산집합 | Uncountable set | 가산집합이 아닌 집합 |

일부 문헌에서는 countable을 가산무한이라는 뜻으로만 사용한다. 이 문서에서는 유한집합까지 포함하는 용어로 사용한다. denumerable의 부정은 문자 그대로는 유한집합도 포함할 수 있으므로, 무한이면서 가산무한이 아닌 집합에는 비가산집합이라는 용어를 사용하는 것이 명확하다.

가산무한집합 $A$의 전단사 $f:\mathbb N\to A$는 열거(enumeration)를 제공한다.

$$A=\{a_1,a_2,\ldots\},\qquad a_n=f(n).$$

이때 각 원소는 정확히 한 번 등장한다. 열거 순서는 원소의 수학적 대소관계와 무관하다. 예를 들어 유리수는 크기 순으로 자연수처럼 나열할 수 없더라도 가산무한집합이다.

### 가산성을 판정하는 방법

**정리.** 다음 조건은 서로 동치이다.

1. $A$는 가산집합이다.
2. 단사 $A\to\mathbb N$이 존재한다.
3. $A=\varnothing$이거나 전사 $\mathbb N\to A$가 존재한다.

증명의 핵심: 단사 $j:A\to\mathbb N$가 존재하면 $A\approx j(A)$이다. 자연수의 부분집합이 무한이라면 가장 작은 원소부터 차례대로 열거할 수 있으므로 가산무한이고, 그렇지 않으면 유한이다. 전사 $p:\mathbb N\to A$가 존재하면 각 $a\in A$에 대해

$$j(a)=\min\{n\in\mathbb N\mid p(n)=a\}$$

로 정의하여 단사를 얻는다. 비공집합인 유한집합은 원소들을 반복해 열거하면 자연수로부터의 전사를 구성할 수 있다.

따라서 가산집합의 부분집합은 항상 가산집합이며, 가산무한집합의 무한 부분집합은 가산무한집합이다.

### 정리 1. 자연수의 곱집합은 가산무한이다

$\mathbb N_0\times\mathbb N_0$을 대각선 방향으로 열거한다. 다음 칸토어 짝짓기 함수(Cantor pairing function)를 사용할 수 있다.

$$p(m,n)=\frac{(m+n)(m+n+1)}2+n.$$

$m+n=s$인 순서쌍들의 함수값은 $s(s+1)/2$부터 $(s+1)(s+2)/2-1$까지의 연속된 정수이다. 각 대각선의 값은 서로 겹치지 않으며 모든 음이 아닌 정수를 정확히 한 번 포함한다. 따라서 $p$는 전단사이다.

$$\mathbb N_0\times\mathbb N_0\approx\mathbb N_0\approx\mathbb N.$$

같은 이유로 모든 양의 유한 정수 $k$에 대해 $\mathbb N^k\approx\mathbb N$이다. 가산집합의 유한곱은 가산이고, 모든 성분이 비공집합이며 적어도 하나가 가산무한이면 그 유한곱은 가산무한이다.

### 정리 2. 가산개의 가산집합의 합집합은 가산집합이다

가산 첨수집합 $I$와 가산집합들의 첨수족 $(A_i)_{i\in I}$에 대해

$$\bigcup_{i\in I}A_i$$

는 가산집합이다.

증명: 공집합 성분을 제외하고 첨수를 자연수의 부분집합으로 식별한다. 각 $A_i$에 대해 단사 $j_i:A_i\to\mathbb N$를 선택한다. 임의의 $a\in\bigcup_i A_i$에 대해

$$i(a)=\min\{i\in I\mid a\in A_i\}$$

로 정의하면

$$a\mapsto(i(a),j_{i(a)}(a))$$

는 $\mathbb N\times\mathbb N$으로의 단사이다. 따라서 합집합은 가산이다. 적어도 하나의 $A_i$가 가산무한이면 합집합도 무한이므로 가산무한이다.

주의:

- 첨수집합의 가산성이 중요하다. 비가산개의 한 원소 집합을 합하면 비가산집합도 얻을 수 있다.
- 각 $A_i$의 단사를 동시에 선택하는 단계에는 일반적으로 가산선택공리(countable axiom of choice)가 충분하다. ZF만으로 모든 가산집합의 가산합집합이 가산임을 증명할 수는 없다.
- 가산합집합과 가산곱은 다르다. 가산개의 가산집합의 곱은 비가산일 수 있다. 대표적으로 $\{0,1\}^{\mathbb N}$은 비가산이다.

### 정리 3. 정수와 유리수는 가산무한이다

정수 집합에 대해

$$h:\mathbb Z\to\mathbb N,\qquad h(z)=\begin{cases}2z+1&z\ge0,\\-2z&z<0\end{cases}$$

는 홀수와 짝수를 이용한 전단사이다. 따라서 $\mathbb Z\approx\mathbb N$이다.

모든 유리수는 $m\in\mathbb Z$, $n\in\mathbb N$에 대해 $m/n$으로 표현된다. 그러므로

$$q:\mathbb Z\times\mathbb N\to\mathbb Q,\qquad q(m,n)=\frac mn$$

은 전사이다. $\mathbb Z\times\mathbb N$이 가산무한이므로 $\mathbb Q$는 가산이고, $\mathbb N\subseteq\mathbb Q$이므로 무한이다. 따라서 $\mathbb Q\approx\mathbb N$이다.

### 정리 4. 무한집합은 가산무한 부분집합을 갖는다

ZFC에서 무한집합 $A$는 서로 다른 원소 $a_1,a_2,\ldots$를 선택할 수 있으므로 $\{a_n\mid n\in\mathbb N\}\subseteq A$는 가산무한이다. 이 명제는 선택공리 없이 일반적으로 보장되지 않는다.

### 정리 5. 열린구간 $(0,1)$은 비가산집합이다

**증명 (칸토어의 대각선 논법, Cantor's diagonal argument).**

$(0,1)$이 가산무한이라고 가정한다. 그러면 전단사 $f:\mathbb N\to(0,1)$이 존재한다. 각 $f(n)$을 끝에 $9$가 무한히 반복되지 않는 십진 전개로 나타낸다.

$$
\begin{aligned}
f(1)&=0.a_{11}a_{12}a_{13}\cdots,\\
f(2)&=0.a_{21}a_{22}a_{23}\cdots,\\
f(3)&=0.a_{31}a_{32}a_{33}\cdots,\\
&\ \vdots
\end{aligned}
$$

새로운 실수 $z=0.z_1z_2z_3\cdots$를 다음과 같이 정의한다.

$$z_n=\begin{cases}1&a_{nn}\ne1,\\2&a_{nn}=1.\end{cases}$$

모든 자리의 숫자는 $1$ 또는 $2$이므로 $z\in(0,1)$이며 지정한 십진 표현 관례도 만족한다.

임의의 $n\in\mathbb N$에 대해 $z_n\ne a_{nn}$이다. 따라서 $z$와 $f(n)$은 $n$번째 자리에서 다르며, 십진 표현의 유일성에 의해 서로 다른 실수이다.

$$\forall n\in\mathbb N\,(z\ne f(n)).$$

즉 $z\in(0,1)$이나 $z\notin f(\mathbb N)$이다. 이는 $f$의 전사성과 모순이다. $(0,1)$은 무한집합이므로 가산집합도 아니다. 따라서 비가산집합이다.

유리수의 열거에 같은 논법을 적용해도 모순이 되지는 않는다. 만들어진 새로운 무한 소수가 유리수라는 보장이 없기 때문이다. 대각선 논법이 모순을 만들려면 구성한 대상이 원래 열거하려던 집합에 반드시 속해야 한다.

### 정리 6. 실수·무리수·복소수 집합은 비가산이다

- $\mathbb R$: 비가산 부분집합 $(0,1)$을 포함하므로 비가산이다.
- $\mathbb R\setminus\mathbb Q$: 만약 가산이라면 $\mathbb R=(\mathbb R\setminus\mathbb Q)\cup\mathbb Q$도 가산이 되어 모순이다.
- $\mathbb C$: $\mathbb R$에서 $\mathbb C$로의 단사 $x\mapsto x+0i$가 존재하므로 비가산이다.

여기까지는 비가산임을 확인한 것이며, 각 집합의 정확한 기수가 같은지 여부는 기수의 비교와 연산을 통해 증명한다.

## 4. 기수 (Cardinal number)

### 정의

기수(cardinality)는 집합의 크기를 나타낸다. $|A|$, $\text{card}(A)$ 또는 $\#A$로 표기한다. 이 문서에서는 $|A|$를 사용한다.

$$|A|=|B|\Leftrightarrow A\approx B.$$

ZFC의 엄밀한 집합론에서는 선택공리로 모든 집합을 정렬(well-ordering)할 수 있으며, $A$와 등기수인 순서수 중 가장 작은 순서수(초기순서수, initial ordinal)를 $|A|$로 정의할 수 있다. 이 정의에 의해 각 집합의 기수는 유일하다.

- 유한기수(finite cardinal): $0,1,2,\ldots$이다.
- 무한기수(infinite cardinal), 초한기수(transfinite cardinal): 유한기수가 아닌 기수이다.
- $\aleph_0=|\mathbb N|$: 가장 작은 무한기수이다.
- $\mathfrak c=|\mathbb R|$: 연속체의 기수(cardinality of the continuum)이다.

기수는 크기만 나타내며 순서수(ordinal)는 순서형까지 나타낸다. 예를 들어 기수에서 $1+\aleph_0=\aleph_0+1=\aleph_0$이지만, 순서수에서는 $1+\omega=\omega$이고 $\omega+1>\omega$이다.

### 기수의 비교

$$
\begin{aligned}
|A|\le|B|&\Leftrightarrow\exists\text{ 단사 }f:A\to B,\\
|A|<|B|&\Leftrightarrow(|A|\le|B|\land |A|\ne|B|).
\end{aligned}
$$

$|A|\le|B|$는 $A$가 $B$의 어떤 부분집합과 등기수라는 뜻이다. $|A|<|B|$는 $A$에서 $B$로의 단사는 존재하지만 반대 방향의 단사는 존재하지 않는다는 뜻과 동치이다.

기수의 비교는 다음 성질을 만족한다.

- 반사성: $|A|\le|A|$이다.
- 추이성: $|A|\le|B|\land |B|\le|C|\Rightarrow |A|\le|C|$이다. 단사의 합성이 단사이기 때문이다.
- 반대칭성: 칸토어–슈뢰더–베른슈타인 정리에 의해 성립한다.
- 전체성: ZFC에서는 임의의 두 기수에 대해 $|A|\le|B|$ 또는 $|B|\le|A|$이다. 일반적인 집합의 기수 비교 가능성은 선택공리와 동치이다.

### 칸토어–슈뢰더–베른슈타인 정리 (Cantor–Schröder–Bernstein theorem)

두 단사 $f:A\to B$, $g:B\to A$가 존재하면 전단사 $h:A\to B$가 존재한다.

$$|A|\le|B|\land |B|\le|A|\Rightarrow |A|=|B|.$$

칸토어–베른슈타인 정리 또는 슈뢰더–베른슈타인 정리라고도 한다. 서로 다른 두 정리가 아니라 동일한 정리의 표현이다. 선택공리는 필요하지 않다.

**증명.**

$$
A_0=A\setminus g(B),\qquad A_{n+1}=g(f(A_n)),\qquad D=\bigcup_{n\in\mathbb N_0}A_n.
$$

$A\setminus D\subseteq g(B)$이므로 $g^{-1}:g(B)\to B$를 사용할 수 있다. 다음 함수를 정의한다.

$$h(a)=\begin{cases}f(a)&a\in D,\\g^{-1}(a)&a\notin D.\end{cases}$$

여기서 $g(f(D))=\bigcup_{n\ge1}A_n=D\setminus A_0$이다. 따라서 모든 $b\in B$에 대해

$$g(b)\in D\Leftrightarrow g(b)\in g(f(D))\Leftrightarrow b\in f(D)$$

이다. 마지막 동치는 $g$의 단사성에 의한다.

그러므로 $h$의 첫 번째 분기는 $D$에서 $f(D)$로의 전단사이고, 두 번째 분기는 $A\setminus D$에서 $B\setminus f(D)$로의 전단사이다. 두 분기의 정의역과 치역은 각각 서로소이며 전체 집합을 덮으므로 $h$는 전단사이다.

## 5. 멱집합과 칸토어 정리 (Power set and Cantor's theorem)

### 멱집합

집합 $A$의 모든 부분집합으로 구성된 집합을 멱집합(power set)이라 한다.

$$\mathcal P(A)=\{B\mid B\subseteq A\}.$$

예를 들어 $A=\{1,2\}$이면 $\mathcal P(A)=\{\varnothing,\{1\},\{2\},\{1,2\}\}$이다.

참고: 부분순서집합 $(P,\le)$에서 서로 다른 임의의 두 원소가 비교 불가능한 부분집합을 반사슬(antichain)이라 한다. 특히 $(\mathcal P(A),\subseteq)$에서 $\{\{1\},\{2\}\}$는 반사슬이다.

### 멱집합과 지시함수의 대응

각 $S\subseteq A$에는 유일한 지시함수 $\mathbf1_S:A\to\{0,1\}$가 대응한다.

$$\mathbf1_S(a)=\begin{cases}1&a\in S,\\0&a\notin S.\end{cases}$$

반대로 모든 함수 $u:A\to\{0,1\}$에는 부분집합 $u^{-1}(\{1\})$이 대응한다. 두 대응은 서로의 역함수이므로 전단사이다.

$$\mathcal P(A)\approx\{0,1\}^A,\qquad |\mathcal P(A)|=2^{|A|}.$$

### 칸토어 정리

**정리.** 모든 집합 $A$에 대해

$$|A|<|\mathcal P(A)|=2^{|A|}.$$

**증명.** 먼저 $a\mapsto\{a\}$는 단사 $A\to\mathcal P(A)$이므로 $|A|\le|\mathcal P(A)|$이다.

이제 전사 $f:A\to\mathcal P(A)$가 존재한다고 가정한다. 다음 부분집합을 구성한다.

$$D=\{a\in A\mid a\notin f(a)\}.$$

$D\in\mathcal P(A)$이고 $f$는 전사이므로 어떤 $d\in A$에 대해 $f(d)=D$이다. 그런데 정의에 의해

$$d\in D\Leftrightarrow d\notin f(d)\Leftrightarrow d\notin D.$$

이는 모순이다. 따라서 전사가 존재하지 않으며 전단사도 존재하지 않는다. 그러므로 $|A|<|\mathcal P(A)|$이다.

이 정리는 자연수나 실수에 국한되지 않는다. 임의의 집합보다 더 큰 기수의 집합이 존재하며, 따라서 가장 큰 기수는 존재하지 않는다.

## 6. 연속체의 기수 (Cardinality of the continuum)

**정리.**

$$|\mathbb R|=|\mathcal P(\mathbb N)|=|\{0,1\}^{\mathbb N}|=2^{\aleph_0}=\mathfrak c.$$

증명: 멱집합과 이진수열 집합의 등기수는 지시함수의 대응으로 이미 증명하였다. 이제 양방향 단사를 구성한다.

1. $\{0,1\}^{\mathbb N}\to\mathbb R$: 이진수열 $(b_n)$을

   $$T((b_n))=\sum_{n=1}^\infty\frac{2b_n}{3^n}$$

   으로 보낸다. 두 수열이 처음으로 다른 자리의 번호가 $k$라면 그 자리에서 발생하는 차이는 $2/3^k$이고, 뒤쪽에서 상쇄될 수 있는 차이의 최대값은 $\sum_{n>k}2/3^n=1/3^k$이다. 따라서 결과는 서로 다르므로 단사이다.

2. $\mathbb R\to\mathcal P(\mathbb N)$: 유리수의 전단사 열거 $\mathbb Q=\{q_1,q_2,\ldots\}$를 고정하고

   $$L(x)=\{n\in\mathbb N\mid q_n<x\}$$

   로 정의한다. $x<y$이면 유리수의 조밀성에 의해 $x<q_n<y$인 $q_n$이 존재하므로 $n\notin L(x)$이고 $n\in L(y)$이다. 따라서 $L(x)\ne L(y)$이며 단사이다.

칸토어–슈뢰더–베른슈타인 정리에 의해 $\mathbb R\approx\mathcal P(\mathbb N)$이다.

특히 칸토어 정리로부터 $\aleph_0<\mathfrak c$이다.

## 7. 기수의 연산 (Cardinal arithmetic)

### 기수의 합과 곱

$|A|=\kappa$, $|B|=\lambda$라 하자.

- 기수의 덧셈: 서로소 합집합(disjoint union)의 기수로 정의한다.

  $$\kappa+\lambda=|A\sqcup B|,\qquad A\sqcup B=(A\times\{0\})\cup(B\times\{1\}).$$

  $A,B$가 이미 서로소이면 $\kappa+\lambda=|A\cup B|$이다.

- 기수의 곱셈: 곱집합의 기수로 정의한다.

  $$\kappa\lambda=|A\times B|.$$

대표 집합을 등기수인 다른 집합으로 바꾸어도 각각의 합집합과 곱집합 사이에 전단사를 구성할 수 있으므로 연산 결과는 변하지 않는다.

### 연산법칙

$$
\begin{aligned}
\kappa+\lambda&=\lambda+\kappa,&\kappa\lambda&=\lambda\kappa,\\
(\kappa+\lambda)+\mu&=\kappa+(\lambda+\mu),&(\kappa\lambda)\mu&=\kappa(\lambda\mu),\\
\kappa(\lambda+\mu)&=\kappa\lambda+\kappa\mu,\\
\kappa+0&=\kappa,&\kappa\cdot1&=\kappa,\\
\kappa\cdot0&=0.
\end{aligned}
$$

이들은 집합 사이의 전단사에 의해 유도된다. 예를 들어 곱셈의 교환법칙은 $(a,b)\mapsto(b,a)$라는 전단사에서 따르며, 분배법칙은 $A\times(B\sqcup C)\approx(A\times B)\sqcup(A\times C)$라는 자연적인 전단사에서 따른다.

### 무한기수의 덧셈과 곱셈

ZFC에서 적어도 하나가 무한인 두 기수 $\kappa,\lambda$에 대해

$$\kappa+\lambda=\max\{\kappa,\lambda\}.$$

두 기수가 모두 양수이고 적어도 하나가 무한이면

$$\kappa\lambda=\max\{\kappa,\lambda\}.$$

일반적인 증명에는 초한기수와 정렬에 관한 이론이 사용된다. 다음은 이 정리의 대표적인 결과이다.

$$
\begin{aligned}
\aleph_0+1&=\aleph_0,&\aleph_0+\aleph_0&=\aleph_0,\\
\mathfrak c+\mathfrak c&=\mathfrak c,&\aleph_0+\mathfrak c&=\mathfrak c,\\
\aleph_0\aleph_0&=\aleph_0,&\mathfrak c\mathfrak c&=\mathfrak c,\\
\aleph_0\mathfrak c&=\mathfrak c.
\end{aligned}
$$

양의 유한 정수 $k$에 대해 $\aleph_0^k=\aleph_0$이다. 이는 자연수의 유한곱이 가산무한이라는 사실과 일치한다.

무한기수에서는 유한기수의 산술법칙 중 소거법칙이 성립하지 않을 수 있다. 예를 들어 $\aleph_0+1=\aleph_0+2$이지만 $1\ne2$이다. 따라서 무한기수의 차나 나눗셈을 일반적으로 덧셈 및 곱셈의 역연산으로 정의할 수 없다.

### 무리수 및 복소수 집합의 정확한 기수

$|\mathbb R\setminus\mathbb Q|=\lambda$라 하자. 무리수 집합은 비가산이므로 $\lambda>\aleph_0$이다. 서로소 합집합 분해와 무한기수의 덧셈에 의해

$$\mathfrak c=|\mathbb R|=\aleph_0+\lambda=\lambda.$$

따라서 $|\mathbb R\setminus\mathbb Q|=\mathfrak c$이다.

또한 $z=x+iy\mapsto(x,y)$는 $\mathbb C\to\mathbb R^2$의 전단사이다.

$$|\mathbb C|=|\mathbb R^2|=\mathfrak c^2=\mathfrak c.$$

일반적으로 모든 양의 유한 정수 $n$에 대해 $|\mathbb R^n|=\mathfrak c$이다. 단, 등기수라는 사실은 차원이나 위상구조가 동일함을 뜻하지 않는다.

## 8. 기수의 거듭제곱 (Cardinal exponentiation)

### 정의

$|A|=\kappa$, $|B|=\lambda$에 대하여 함수집합(function set)

$$B^A=\{f\mid f:A\to B\}$$

의 기수로 기수의 거듭제곱을 정의한다.

$$\lambda^\kappa=|B^A|.$$

밑은 공역의 기수이고, 지수는 정의역의 기수이다. $A$가 $m$개의 원소, $B$가 $n$개의 원소를 가지면 각 입력마다 $n$개의 출력 중 하나를 선택하므로 함수의 개수는 $n^m$이다.

집합 $B$는 공집합이어도 되고 $A$도 공집합이어도 된다. 빈 정의역의 함수는 정확히 하나이므로 $\lambda^0=1$이며, 특히 기수 계산에서는 $0^0=1$이다. $\kappa>0$이면 $0^\kappa=0$이다.

$\{0,1\}^A$를 $2^A$로 표기하기도 한다. 이는 이진값 함수 전체의 집합이고 $\mathcal P(A)$와 자연적으로 전단사이다. 집합과 기수를 구별하면 $2^{|A|}$는 기수이다.

### 거듭제곱 법칙

$$
\begin{aligned}
\kappa^\lambda\kappa^\mu&=\kappa^{\lambda+\mu},\\
(\kappa^\lambda)^\mu&=\kappa^{\lambda\mu},\\
(\kappa\lambda)^\mu&=\kappa^\mu\lambda^\mu.
\end{aligned}
$$

각 항등식은 다음과 같은 함수집합 사이의 전단사에 근거한다.

- $X^A\times X^B\approx X^{A\sqcup B}$: 두 함수를 서로소 합집합 위의 하나의 함수로 결합한다.
- $(X^A)^B\approx X^{A\times B}$: $F:B\to X^A$를 $H:A\times B\to X$, $H(a,b)=F(b)(a)$로 대응시킨다.
- $(X\times Y)^A\approx X^A\times Y^A$: 순서쌍을 출력하는 함수를 두 좌표함수로 분리한다.

기수의 거듭제곱은 밑에 대해 단조적이며, 밑이 양수이면 지수에 대해서도 단조적이다. 예를 들어 $\kappa\le\lambda$이면 단사를 합성하여 $\kappa^\mu\le\lambda^\mu$를 얻는다. 지수에 대한 단조성은 밑이 양수일 때 임의의 고정된 출력값으로 함수를 확장하여 증명할 수 있다. 밑이 $0$이면 $0^0=1>0^1$이므로 지수에 대한 단조성은 성립하지 않는다.

### 대표적인 초한기수의 거듭제곱

**정리.**

$$2^{\aleph_0}=\aleph_0^{\aleph_0}=\mathfrak c^{\aleph_0}=\mathfrak c.$$

증명: $2\le\aleph_0\le\mathfrak c$이므로

$$2^{\aleph_0}\le\aleph_0^{\aleph_0}\le\mathfrak c^{\aleph_0}.$$

한편 거듭제곱 법칙에 의해

$$\mathfrak c^{\aleph_0}=(2^{\aleph_0})^{\aleph_0}=2^{\aleph_0\cdot\aleph_0}=2^{\aleph_0}=\mathfrak c.$$

따라서 모든 중간 기수가 같아야 한다. 즉 자연수열 전체의 집합 $\mathbb N^{\mathbb N}$과 실수열 전체의 집합 $\mathbb R^{\mathbb N}$은 모두 연속체의 기수를 갖는다.

**정리.**

$$2^{\mathfrak c}=\aleph_0^{\mathfrak c}=\mathfrak c^{\mathfrak c}.$$

증명: 단조성으로 $2^{\mathfrak c}\le\aleph_0^{\mathfrak c}\le\mathfrak c^{\mathfrak c}$이다. 또한

$$\mathfrak c^{\mathfrak c}=(2^{\aleph_0})^{\mathfrak c}=2^{\aleph_0\mathfrak c}=2^{\mathfrak c}.$$

따라서 모두 같다. 특히 모든 실수에서 실수로 가는 함수의 집합 $\mathbb R^{\mathbb R}$은 실수 집합보다 큰 기수 $2^{\mathfrak c}$를 갖는다.

### 거듭제곱이 항상 더 큰 기수를 만드는 것은 아니다

칸토어 정리는 모든 기수 $\kappa$에 대해 $\kappa<2^\kappa$임을 보장한다. 임의의 양의 지수에 대해 밑보다 결과가 반드시 커진다는 뜻은 아니다. 예를 들어

$$\aleph_0^2=\aleph_0,\qquad\mathfrak c^{\aleph_0}=\mathfrak c.$$

## 9. 연속체 가설 (Continuum hypothesis, CH)

$\aleph_1$은 $\aleph_0$보다 큰 가장 작은 기수이다. 칸토어 정리에 의해 $\aleph_0<2^{\aleph_0}=\mathfrak c$이지만, $\mathfrak c$가 반드시 $\aleph_1$과 같은지는 별개의 문제이다.

연속체 가설은 다음 명제이다.

$$\mathrm{CH}:\quad 2^{\aleph_0}=\aleph_1.$$

이는 자연수 집합보다 크고 실수 집합보다 작은 기수가 존재하지 않는다는 주장과 ZFC에서 동치이다. 즉 $\aleph_0<\kappa<\mathfrak c$를 만족하는 기수 $\kappa$가 없다는 것이다.

괴델과 코언의 결과에 의해 ZFC가 무모순이라면 CH도 그 부정도 ZFC에서 증명할 수 없다. 이를 독립성(independence)이라 한다. 칸토어 정리와 달리 CH의 참·거짓은 주어진 공리계만으로 결정되지 않는다.

## 10. 요약

| 집합 | 기수 | 분류 |
|---|---|---|
| $\varnothing$ | $0$ | 유한 |
| $[n]$ | $n$ | 유한 |
| $\mathbb N,\mathbb Z,\mathbb Q,\mathbb N^2$ | $\aleph_0$ | 가산무한 |
| $(0,1),\mathbb R,\mathbb R\setminus\mathbb Q,\mathbb C$ | $\mathfrak c$ | 비가산 |
| $\mathcal P(\mathbb N),\{0,1\}^{\mathbb N},\mathbb N^{\mathbb N},\mathbb R^{\mathbb N}$ | $\mathfrak c$ | 비가산 |
| $\mathcal P(\mathbb R),\mathbb R^{\mathbb R}$ | $2^{\mathfrak c}$ | 비가산 |

따라서

$$0<1<2<\cdots<\aleph_0<\mathfrak c<2^{\mathfrak c}.$$

## 11. 연습문제

1. $A=\{x,y,z\}$, $B=\{a,b\}$일 때 $|A|$, $|B|$, $|A\times B|$, $|B^A|$를 구한다.
2. $\mathbb Z,\mathbb N,\mathbb Q,\mathbb R$의 유한·무한 여부 및 가산성을 판정한다.
3. $\mathbb Z\times\mathbb N$, $\mathbb Z\times\mathbb Q$, $\mathbb Q\times\mathbb Q$가 가산무한임을 증명한다.
4. $|\mathbb R\setminus\mathbb Q|=\mathfrak c$임을 증명한다.
5. $|\{0,1\}^{\mathbb N}|>\aleph_0$임을 대각선 논법으로 직접 증명한다.
6. $A\approx B$이고 $C\approx D$이면 $A\times C\approx B\times D$임을 증명한다.

### 풀이

**1번.** $|A|=3$, $|B|=2$, $|A\times B|=6$, $|B^A|=2^3=8$이다. 함수집합에서는 세 입력 각각에 대해 두 가지 출력이 가능하다.

**2번.** 네 집합은 모두 무한이다. $\mathbb Z,\mathbb N,\mathbb Q$는 가산무한이고 $\mathbb R$은 비가산이다.

**3번.** 전단사 $u:\mathbb Z\to\mathbb N$, $v:\mathbb Q\to\mathbb N$를 고정한다. $(z,n)\mapsto(u(z),n)$, $(z,q)\mapsto(u(z),v(q))$, $(q,r)\mapsto(v(q),v(r))$는 각각 해당 곱집합에서 $\mathbb N^2$로의 전단사이다. $\mathbb N^2\approx\mathbb N$이므로 세 집합은 가산무한이다.

**4번.** 7절의 무한기수 덧셈을 이용한 증명 외에도 다음과 같은 직접적인 증명이 가능하다.

$Q_n=\{q+n\sqrt2\mid q\in\mathbb Q\}$ ($n\in\mathbb N_0$)라 하자. 서로 다른 $n,m$에 대해 $Q_n\cap Q_m=\varnothing$이다. 만약 $q+n\sqrt2=r+m\sqrt2$라면 $(n-m)\sqrt2=r-q\in\mathbb Q$가 되어 모순이기 때문이다. 특히 $Q_0=\mathbb Q$이고 $n\ge1$이면 $Q_n$의 모든 원소는 무리수이다.

다음 함수를 정의한다.

$$F(x)=\begin{cases}x+\sqrt2&x\in\bigcup_{n\ge0}Q_n,\\x&x\notin\bigcup_{n\ge0}Q_n.\end{cases}$$

첫 번째 분기에서는 $Q_n$을 $Q_{n+1}$로 일대일 대응시키고, 나머지 원소는 그대로 둔다. 따라서 $F$는 $\mathbb R$에서 $\mathbb R\setminus\mathbb Q$로의 전단사이다.

**5번.** 모든 이진수열을 $s_1,s_2,\ldots$로 열거할 수 있다고 가정하고 $t(n)=1-s_n(n)$으로 정의한다. $t$는 이진수열이지만 모든 $n$에 대해 $n$번째 자리에서 $s_n$과 다르므로 열거에 포함되지 않는다. 모순이다.

**6번.** 전단사 $f:A\to B$, $g:C\to D$를 고정한다. 곱사상

$$f\times g:A\times C\to B\times D,\qquad(a,c)\mapsto(f(a),g(c))$$

은 역함수 $f^{-1}\times g^{-1}$를 가지므로 전단사이다.

## 참고문헌

- Bob Dumas and John E. McCarthy, *Transition to Higher Mathematics*, [6.4 Countable Sets](https://math.libretexts.org/Bookshelves/Mathematical_Logic_and_Proof/Transition_to_Higher_Mathematics_%28Dumas_and_McCarthy%29/06%3A_New_Page/6.04%3A_Countable_Sets).
- Dana C. Ernst, *An Introduction to Proof via Inquiry-Based Learning*, [9.5 Uncountable Sets](https://math.libretexts.org/Bookshelves/Mathematical_Logic_and_Proof/An_Introduction_to_Proof_via_Inquiry-Based_Learning_%28Ernst%29/09%3A_New_Page/9.5%3A_Uncountable_Sets).
- Andrew Marks, [Set Theory](https://math.ucla.edu/~marks/notes/set_theory_notes_4.pdf), 특히 선택공리의 약한 형태와 가산합집합에 관한 절.
- Stanford Encyclopedia of Philosophy, [The Continuum Hypothesis](https://plato.stanford.edu/entries/continuum-hypothesis/).
- Karel Hrbacek and Thomas Jech, *Introduction to Set Theory*, 3rd ed., 1999.
