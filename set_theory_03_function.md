# 함수 (Function)

## 1. 함수의 정의

두 집합 $X,Y$ 사이의 함수(function) 또는 사상(map, mapping) $f:X\to Y$는 $X$의 각 원소에 $Y$의 원소를 정확히 하나 대응시키는 관계이다.

엄밀하게는 정의역 $X$, 공역 $Y$ 및 함수의 그래프 $\Gamma_f\subseteq X\times Y$를 지정하며, 그래프는 다음 조건을 만족한다.

1. 존재성: $\forall x\in X,\ \exists y\in Y,\ ((x,y)\in\Gamma_f)$이다.
2. 유일성: $\forall x\in X,\ \forall y_1,y_2\in Y,\ (((x,y_1)\in\Gamma_f\land(x,y_2)\in\Gamma_f)\to y_1=y_2)$이다.

두 조건을 하나로 표현하면 다음과 같다.

$$\forall x\in X,\ \exists!y\in Y,\ ((x,y)\in\Gamma_f).$$

이 유일한 $y$를 $f(x)$라고 표기한다. 따라서

$$\Gamma_f=\{(x,f(x))\mid x\in X\}.$$

$f:X\to Y$는 정의역과 공역을 지정하는 표기이며, $x\mapsto f(x)$는 원소의 대응을 나타내는 표기이다. 함수와 그래프를 동일시하는 집합론적 관례도 있으나, 여기서는 공역을 명시적으로 보존하기 위해 함수와 그래프를 구분한다.

함수의 정의는 서로 다른 두 입력이 같은 출력에 대응하는 것을 금지하지 않으며, 공역의 모든 원소가 출력으로 등장할 것을 요구하지도 않는다. 이 두 조건은 각각 단사성과 전사성에 해당한다.

### 함수의 구성요소

| 용어 | 영어 | 정의 |
|---|---|---|
| 정의역 | Domain | $X$ |
| 공역 | Codomain | $Y$ |
| 함수값, 상 | Function value, image | $f(x)$ |
| 치역 | Range, image | $f(X)=\{f(x)\mid x\in X\}$ |
| 그래프 | Graph | $\Gamma_f=\{(x,f(x))\mid x\in X\}$ |
| 역상, 원상 | Preimage, inverse image | $\{x\in X\mid f(x)\in B\}$ ($B\subseteq Y$) |

원소 $y\in Y$에 대응하는 입력은 존재하지 않거나 여러 개 존재할 수 있다. 따라서 원상을 일반적으로 하나의 원소가 아닌 집합으로 취급한다.

### 함수의 동일성

두 함수 $f:X\to Y$와 $g:X'\to Y'$가 동일할 필요충분조건은 $X=X'$, $Y=Y'$이고 모든 $x\in X$에 대해 $f(x)=g(x)$인 것이다.

예를 들어 $f:\mathbb R\to\mathbb R$, $f(x)=x^2$와 $g:\mathbb R\to[0,\infty)$, $g(x)=x^2$는 함수식과 그래프가 동일하지만 공역이 다르다. 따라서 $f$는 전사가 아니지만 $g$는 전사이다.

### 제한과 확장 (Restriction and extension)

- 제한: 기존 함수에서 일부 입력만 사용하도록 정의역을 좁히는 것
- 확장: 기존 함수의 대응을 유지하면서 정의역을 넓히는 것

$A\subseteq X$에 대한 제한함수는

$$f|_A:A\to Y,\qquad x\mapsto f(x)$$

이며, 그래프는 $\Gamma_{f|_A}=\Gamma_f\cap(A\times Y)$이다. $g=f|_A$이면 $f$는 $g$의 확장(extension)이다. 또한 $f(X)\subseteq B\subseteq Y$이면 공역을 $B$로 축소한 함수 $X\to B$를 정의할 수 있다(corestriction).

## 2. 단사·전사·전단사

함수 $f:X\to Y$에 대하여 다음과 같이 정의한다.

| 성질 | 영어 | 필요충분조건 |
|---|---|---|
| 단사 | Injection, injective, 일대일, one-to-one | $\forall x_1,x_2\in X,\ (f(x_1)=f(x_2)\to x_1=x_2)$ |
| 전사 | Surjection, surjective, onto | $\forall y\in Y,\ \exists x\in X,\ (f(x)=y)$ |
| 전단사 | Bijection, bijective, 일대일대응 | 단사이면서 전사이다. |

전사성은 $f(X)=Y$와 동치이다. 단사성은 서로 다른 입력의 출력이 서로 다르다는 조건과 동치이다. 전단사성은 다음과 같이 표현할 수 있다.

$$\forall y\in Y,\ \exists!x\in X,\ (f(x)=y).$$

전단사가 존재한다는 관계를 $X\sim Y$ 또는 $|X|=|Y|$로 표기한다. $\sim$은 두 집합 사이의 등기수 관계이며 특정 함수 자체의 표준 기호는 아니다. 또한 into는 일반적으로 공역 안으로 대응한다는 의미이므로 단사의 동의어로 사용하지 않는다.

예를 들어 $f:\mathbb R\to\mathbb R$, $f(x)=x^2$는 단사도 전사도 아니다. 정의역을 $[0,\infty)$로 제한하면 단사가 되고, 공역까지 $[0,\infty)$로 변경하면 전단사가 된다.

## 3. 여러 가지 함수

### 항등함수와 상수함수

- 항등함수(identity function): $\text{id}_X:X\to X$, $x\mapsto x$이다. 그래프는 항등관계 $\Delta_X$이다.
- 상수함수(constant function): 어떤 $y_0\in Y$에 대해 모든 $x\in X$에서 $f(x)=y_0$인 함수이다.
- 포함사상(inclusion map): $A\subseteq X$일 때 $\iota:A\hookrightarrow X$, $a\mapsto a$이다. $\iota=\text{id}_X|_A$이며 단사이다.

### 지시함수 (Indicator function, characteristic function)

부분집합 $A\subseteq X$의 지시함수는

$$\mathbf 1_A:X\to\{0,1\},\qquad\mathbf 1_A(x)=\begin{cases}1&x\in A,\\0&x\notin A.\end{cases}$$

이다. 특성함수(characteristic function) 또는 $\chi_A$라고도 표기하지만, 확률론에서 특성함수는 확률변수의 푸리에 변환을 뜻하기도 하므로 지시함수라는 용어가 혼동을 줄인다.

### 선택함수 (Choice function)

첨수족 $(A_i)_{i\in I}$에 대해 선택함수는

$$c:I\to\bigcup_{i\in I}A_i,\qquad\forall i\in I,\ (c(i)\in A_i)$$

를 만족하는 함수이다. 즉, 첨수곱 $\prod_{i\in I}A_i$의 원소이다. 첨수 없는 집합족 $\mathcal F$의 경우 $c:\mathcal F\to\bigcup\mathcal F$와 $c(A)\in A$로 표현한다.

모든 성분집합이 비공집합인 임의의 첨수족에 대해 선택함수의 존재를 보장하는 명제가 선택공리이다. 유한한 족에서는 선택공리 없이도 가능하다.

예를 들어 $I=\{1,2\}$, $A_1=\{a,b\}$, $A_2=\{b,c\}$라 하자. $c(1)=a$, $c(2)=c$로 정한 함수 $c:I\to A_1\cup A_2$는 각 $i$에 대해 $c(i)\in A_i$이므로 선택함수이다. 반면 $d(1)=a$, $d(2)=a$로 정한 함수도 $I\to A_1\cup A_2$이지만, $d(2)=a\notin A_2$이므로 선택함수가 아니다.



### 단조함수 (Monotone function)

순서집합 $(X,\le_X)$, $(Y,\le_Y)$ 사이의 함수에 대해 다음을 정의한다.

| 성질 | 영어 | 조건 (모든 $x_1,x_2\in X$) |
|---|---|---|
| 비감소 (순서보존) | Non-decreasing, order-preserving | $x_1\le_X x_2\to f(x_1)\le_Y f(x_2)$ |
| 비증가 (순서반전) | Non-increasing, order-reversing | $x_1\le_X x_2\to f(x_2)\le_Y f(x_1)$ |
| 엄격히 증가 | Strictly increasing | $x_1<_X x_2\to f(x_1)<_Y f(x_2)$ |
| 엄격히 감소 | Strictly decreasing | $x_1<_X x_2\to f(x_2)<_Y f(x_1)$ |

증가함수(increasing function)의 엄격성에 관한 용어 관례는 문헌마다 다르므로 비감소와 엄격히 증가를 명시적으로 구분한다. 실수함수에서는 비감소 또는 비증가인 함수를 단조함수라 한다.

정의역이 전순서이면 엄격히 증가하거나 감소하는 함수는 단사이다. 서로 다른 두 입력 중 하나는 반드시 다른 하나보다 엄격히 작으므로 함수값도 다르기 때문이다. 일반 부분순서에서는 비교 불가능한 입력들이 존재하므로 이 결론은 성립하지 않을 수 있다. 예를 들어 서로 다른 두 원소가 비교 불가능한 집합에서 상수함수는 엄격한 순서보존 조건을 공허하게 만족한다.

## 4. 합성함수 (Composition of functions)

$f:X\to Y$, $g:Y\to Z$가 주어지면 합성함수는

$$g\circ f:X\to Z,\qquad(g\circ f)(x)=g(f(x))$$

로 정의한다. 관계의 합성과 동일한 순서를 사용하며, $\Gamma_{g\circ f}=\Gamma_g\circ\Gamma_f$이다.

### 합성의 대수적 성질

- 결합법칙: $h:Z\to W$에 대해 $h\circ(g\circ f)=(h\circ g)\circ f$이다. 양변을 $x$에 적용하면 모두 $h(g(f(x)))$이다.
- 항등원 성질: $f\circ\text{id}_X=\text{id}_Y\circ f=f$이다.
- 비가환성: 일반적으로 $g\circ f=f\circ g$는 성립하지 않는다. 두 합성의 정의역과 공역이 모두 맞는 경우에도 성립하지 않을 수 있다. 예를 들어 실수함수 $f(x)=x+1$, $g(x)=2x$에 대해 $(g\circ f)(x)=2x+2$, $(f\circ g)(x)=2x+1$이다.

### 합성과 단사·전사

**정리 1.** $f:X\to Y$, $g:Y\to Z$에 대해 다음 명제들이 성립한다.

1. $f,g$가 모두 단사이면 $g\circ f$도 단사이다.
2. $g\circ f$가 단사이면 $f$는 단사이다.
3. $f,g$가 모두 전사이면 $g\circ f$도 전사이다.
4. $g\circ f$가 전사이면 $g$는 전사이다.

증명:

1. $(g\circ f)(x_1)=(g\circ f)(x_2)$이면 $g$의 단사성으로 $f(x_1)=f(x_2)$이고, $f$의 단사성으로 $x_1=x_2$이다.
2. $f(x_1)=f(x_2)$이면 $g(f(x_1))=g(f(x_2))$이다. 따라서 $g\circ f$의 단사성에 의해 $x_1=x_2$이다.
3. 임의의 $z\in Z$에 대해 $g$의 전사성으로 $g(y)=z$인 $y\in Y$가 존재하고, $f$의 전사성으로 $f(x)=y$인 $x\in X$가 존재한다. 따라서 $(g\circ f)(x)=z$이다.
4. 임의의 $z\in Z$에 대해 합성의 전사성으로 $g(f(x))=z$인 $x\in X$가 존재한다. $y=f(x)\in Y$이면 $g(y)=z$이므로 $g$는 전사이다.

합성함수가 전단사이면 $f$는 단사이고 $g$는 전사이지만, 두 함수가 모두 전단사라는 결론은 성립하지 않는다. 예를 들어 $X=Z=\{0\}$, $Y=\{0,1\}$이고 $f(0)=0$, $g(0)=g(1)=0$이면 $g\circ f=\text{id}_X$이지만 $f$는 전사가 아니고 $g$는 단사가 아니다.

보다 정확히, $g\circ f$가 단사일 필요충분조건은 $f$가 단사이고 $g|_{f(X)}$가 단사라는 것이다. $g\circ f$가 전사일 필요충분조건은 $g(f(X))=Z$이다.

## 5. 역함수와 역관계 (Inverse functions and relations)

함수의 역관계는 그래프의 순서쌍을 교환한 집합이다.

$$\Gamma_f^{-1}=\{(y,x)\in Y\times X\mid f(x)=y\}.$$

이 관계가 정의역 $Y$, 공역 $X$인 함수의 그래프가 되면 그 함수를 역함수(inverse function)라 하고 $f^{-1}:Y\to X$로 표기한다.

**정리 2.** 함수 $f:X\to Y$가 역함수를 가질 필요충분조건은 전단사라는 것이다.

증명 ($\Rightarrow$): 역함수의 정의역은 $Y$이므로 모든 $y\in Y$에 대해 $f(x)=y$인 $x\in X$가 존재한다. 따라서 $f$는 전사이다. 또한 $f(x_1)=f(x_2)=y$라면 역함수의 유일성 조건에 의해 $x_1=x_2$이다. 따라서 단사이다.

증명 ($\Leftarrow$): $f$가 전사이면 각 $y\in Y$에 대응하는 입력 $x$가 적어도 하나 존재하며, 단사이면 그 입력은 유일하다. 따라서 $f^{-1}(y)=x$로 정의하면 함수가 된다. 이때

$$f^{-1}(y)=x\Leftrightarrow f(x)=y.$$

다음 항등식이 성립한다.

$$f^{-1}\circ f=\text{id}_X,\qquad f\circ f^{-1}=\text{id}_Y.$$

단사함수는 공역을 치역 $f(X)$로 축소하면 전단사가 되므로 $f(X)\to X$인 역함수를 갖는다.

### 합성함수의 역함수

$f:X\to Y$, $g:Y\to Z$가 모두 전단사이면 $g\circ f$도 전단사이고

$$(g\circ f)^{-1}=f^{-1}\circ g^{-1}$$

이다. 이는 역관계의 합성법칙으로부터 따르며, 직접 합성해 양방향 항등함수임을 보여도 된다.

### 왼쪽 역함수와 오른쪽 역함수

함수 $f\colon X\to Y$를 고정하자. 집합 $S$의 항등함수는 $\operatorname{id}_S\colon S\to S$, $\operatorname{id}_S(s)=s$로 정의한다.

- **왼쪽 역함수** 또는 **좌역원**은 $h\circ f=\operatorname{id}_X$를 만족하는 함수 $h\colon Y\to X$이다. 이 등식은 $(\forall x\in X)\,[h(f(x))=x]$를 뜻한다.
- **오른쪽 역함수** 또는 **우역원**은 $f\circ k=\operatorname{id}_Y$를 만족하는 함수 $k\colon Y\to X$이다. 이 등식은 $(\forall y\in Y)\,[f(k(y))=y]$를 뜻한다.

좌역원의 존재는 **하나의 함수 $h$가 모든 $x\in X$에서** 위 조건을 만족한다는 뜻이다. 우역원의 존재도 마찬가지로 **하나의 함수 $k$가 모든 $y\in Y$에서** 위 조건을 만족한다는 뜻이다.

#### 1. 단사성과 왼쪽 역함수

**정리.** $f$가 좌역원을 가질 필요충분조건은 $f$가 단사이고, $X\ne\varnothing$이거나 $Y=\varnothing$인 것이다. 특히 $X\ne\varnothing$이면 단사성과 좌역원의 존재가 동치다.

**증명.** 먼저 좌역원 $h\colon Y\to X$가 존재한다고 하자. 임의의 $x_1,x_2\in X$에 대해 $f(x_1)=f(x_2)$이면

$$
x_1=h(f(x_1))=h(f(x_2))=x_2.
$$

양 끝의 등식은 좌역원 조건에서, 가운데 등식은 $f(x_1)=f(x_2)$에서 따른다. 따라서 $f$는 단사다. 또한 $Y\ne\varnothing$이면 임의의 $y\in Y$에 대해 $h(y)\in X$이므로 $X\ne\varnothing$이다.

역으로 $f$가 단사이고 $X\ne\varnothing$이라고 하자. $x_0\in X$를 하나 고정하고 $h\colon Y\to X$를 다음과 같이 정의한다.

$$
h(y)=
\begin{cases}
f(u)=y\text{를 만족하는 유일한 }u\in X, & y\in f(X),\\
x_0, & y\in Y\setminus f(X).
\end{cases}
$$

첫째 경우에는 $y\in f(X)$이므로 원상이 존재하고, $f$가 단사이므로 그 원상이 유일하다. 따라서 $h$는 $Y$의 각 원소에 정확히 하나의 값을 배정한다. 이제 임의의 $x\in X$에 대해 $f(x)\in f(X)$이고, $f(u)=f(x)$를 만족하는 유일한 $u$는 $x$이다. 그러므로

$$
(h\circ f)(x)=h(f(x))=x.
$$

따라서 $h\circ f=\operatorname{id}_X$이다. 이 구성에서 $f(X)$ 위의 $h$ 값은 좌역원 조건에 의해 정해지고, $Y\setminus f(X)$ 위의 값은 $X$ 안에서 자유롭게 정할 수 있다.

$Y=\varnothing$이면 $f\colon X\to Y$가 존재한다는 가정에 의해 $X=\varnothing$이다. 이때 빈 함수 $h\colon\varnothing\to\varnothing$가 좌역원이다. 반면 $X=\varnothing$, $Y\ne\varnothing$이면 빈 함수 $f$는 단사이지만 $h\colon Y\to X$ 자체가 존재하지 않는다. $\square$

#### 2. 전사성과 오른쪽 역함수

**정리.** 우역원을 가진 함수는 전사다. 선택공리를 가정하면 모든 전사함수는 우역원을 가진다.

**증명.** 우역원 $k\colon Y\to X$가 존재한다고 하자. 임의의 $y\in Y$에 대해 $x=k(y)$로 두면

$$
f(x)=f(k(y))=y.
$$

따라서 모든 $y\in Y$가 원상을 가지므로 $f$는 전사다.

역으로 $f$가 전사라 하자. 각 $y\in Y$에 대해 집합

$$
F_y=f^{-1}(\{y\})=\{x\in X:f(x)=y\}
$$

는 비어 있지 않다. 이 집합족의 **선택함수**, 즉 모든 $y\in Y$에 대해 $k(y)\in F_y$를 만족하는 하나의 함수 $k\colon Y\to X$를 취할 수 있다면

$$
(\forall y\in Y)\quad (f\circ k)(y)=f(k(y))=y
$$

이므로 $k$는 우역원이다. 역으로 $k$가 우역원이면 $f(k(y))=y$이므로 $k(y)\in F_y$이다. 따라서 주어진 전사함수의 우역원이 존재한다는 것은 그 원상 집합족에 선택함수가 존재한다는 것과 동치다. $\square$

**선택공리와의 관계.** ZF 위에서 “모든 전사함수가 우역원을 갖는다”는 명제는 선택공리와 동치다. 선택공리에서 우역원의 존재가 따르는 방향은 위에서 증명했다. 반대로 모든 전사함수가 우역원을 갖는다고 가정하고, 공집합이 아닌 집합들의 임의의 색인족 $\{S_i:i\in I\}$를 취하자. 집합

$$
D=\{(i,s):i\in I,\ s\in S_i\}
$$

위의 사영 $\pi\colon D\to I$, $\pi(i,s)=i$는 각 $S_i$가 비어 있지 않으므로 전사다. $\pi$의 우역원 $r$은 $\pi(r(i))=i$를 만족하므로 $r(i)=(i,s_i)$이고 $s_i\in S_i$이다. 따라서 $i\mapsto s_i$가 이 집합족의 선택함수다.

#### 3. 양쪽 역함수와 전단사성

**정리.** $f$가 전단사일 필요충분조건은 좌역원과 우역원이 모두 존재하는 것이다. 이때 두 함수는 일치하며, 그 공통 함수가 $f$의 유일한 역함수이다.

**증명.** 좌역원 $h$와 우역원 $k$가 존재한다고 하자. 앞의 두 결과에 의해 $f$는 단사이면서 전사다. 또한 항등함수의 성질과 합성의 결합법칙에 의해

$$
\begin{aligned}
h
&=h\circ\operatorname{id}_Y\\
&=h\circ(f\circ k)\\
&=(h\circ f)\circ k\\
&=\operatorname{id}_X\circ k\\
&=k.
\end{aligned}
$$

따라서 하나의 함수 $h=k$가 두 항등식을 모두 만족한다.

역으로 $f$가 전단사이면, 각 $y\in Y$에 대해 $f(x)=y$를 만족하는 $x\in X$가 전사성에 의해 존재하고 단사성에 의해 유일하다. 이 유일한 원소를 $g(y)$로 정의한다. 정의에 의해 모든 $y\in Y$에서 $f(g(y))=y$이다. 또한 모든 $x\in X$에 대해 $x$가 $f(x)$의 유일한 원상이므로 $g(f(x))=x$이다. 따라서

$$
f\circ g=\operatorname{id}_Y,\qquad
g\circ f=\operatorname{id}_X.
$$

이 두 식을 만족하는 임의의 함수는 각 $y$를 그 유일한 원상으로 보내야 하므로 $g$와 일치한다. 이 유일한 함수를 $f^{-1}$로 쓴다. $\square$

### 취소법칙 (Cancellation laws)

- $f$가 단사이면 적절한 함수 $u,v$에 대해 $f\circ u=f\circ v\Rightarrow u=v$이다(왼쪽 취소).
- $f$가 전사이면 적절한 함수 $u,v$에 대해 $u\circ f=v\circ f\Rightarrow u=v$이다(오른쪽 취소).

모든 적절한 $u,v$에 대해 위 조건이 성립한다면 각각 단사, 전사이다. 왼쪽·오른쪽 역함수의 존재와 취소법칙은 구분되는 개념이다.

## 6. 부분집합의 상과 역상 (Direct image and inverse image)

$f:X\to Y$, $A\subseteq X$, $B\subseteq Y$에 대해 다음을 정의한다.

$$\begin{aligned}
f(A)&=\{y\in Y\mid\exists x\in A,\ (f(x)=y)\}\\
&=\{f(x)\mid x\in A\},\\
f^{-1}(B)&=\{x\in X\mid f(x)\in B\}.
\end{aligned}$$

상은 입력집합의 원소들이 만들어 내는 출력집합이고, 역상은 지정된 출력집합으로 보내지는 입력들의 집합이다. 역상은 $f$가 단사나 전사가 아니더라도 항상 정의된다. $f^{-1}$라는 기호를 공유하지만 역함수와 역상 연산은 다른 개념이다.

엄밀히는 다음과 같이 멱집합 사이의 두 함수를 유도한다.

$$\begin{aligned}
f_*:\mathcal P(X)&\to\mathcal P(Y),\quad A\mapsto f(A),\\
f^*:\mathcal P(Y)&\to\mathcal P(X),\quad B\mapsto f^{-1}(B).
\end{aligned}$$

이를 각각 직접상 사상(direct image map)과 역상 사상(inverse image map)이라 한다. 일반적인 집합함수(set function)는 집합을 입력으로 받는 함수를 뜻하며 이 두 연산에 한정되지 않는다. 예를 들어 측도(measure)나 확률측도도 집합함수이다.

### 기본 성질

$$\begin{aligned}
f(\varnothing)&=\varnothing, & f(\{x\})&=\{f(x)\},\\
f(X)&\subseteq Y, & f^{-1}(Y)&=X,\\
f^{-1}(\varnothing)&=\varnothing.&&
\end{aligned}$$

$y\in f(\{x\})\Leftrightarrow\exists t\in\{x\},\ (y=f(t))\Leftrightarrow y=f(x)$이므로 $f(\{x\})=\{f(x)\}$

상과 역상 연산은 포함관계에 대해 단조적이다.

$$\begin{aligned}
A_1\subseteq A_2&\Rightarrow f(A_1)\subseteq f(A_2),\\
B_1\subseteq B_2&\Rightarrow f^{-1}(B_1)\subseteq f^{-1}(B_2).
\end{aligned}$$

증명: $A_1\subseteq A_2$라고 하면 임의의 $y\in f(A_1)$에 대해 어떤 $x\in A_1$가 존재하여 $y=f(x)$이다. 이때 $x\in A_2$이므로 $y=f(x)\in f(A_2)$이다. 따라서 $f(A_1)\subseteq f(A_2)$이다.

또한 $B_1\subseteq B_2$라고 하면 임의의 $x\in f^{-1}(B_1)$에 대해 $f(x)\in B_1$이다. $B_1\subseteq B_2$이므로 $f(x)\in B_2$, 따라서 $x\in f^{-1}(B_2)$이다. 그러므로 $f^{-1}(B_1)\subseteq f^{-1}(B_2)$이다.

이는 원래 함수 $f$가 순서에 대해 단조함수라는 조건과 무관하게 항상 성립한다.

### 상과 역상의 합성

**정리 3.** 모든 $A\subseteq X$와 $B\subseteq Y$에 대해

$$A\subseteq f^{-1}(f(A)),\qquad f(f^{-1}(B))=B\cap f(X)\subseteq B.$$

증명: $x\in A$이면 $f(x)\in f(A)$이므로 $x\in f^{-1}(f(A))$이다.  
또한 임의의 $y\in Y$에 대해

$$
\begin{aligned}
y\in f(f^{-1}(B))
&\Leftrightarrow\exists x\in f^{-1}(B),\ f(x)=y\\
&\Leftrightarrow\exists x\in X,\ (x\in f^{-1}(B)\land f(x)=y)\\
&\Leftrightarrow\exists x\in X,\ (f(x)\in B\land f(x)=y)\\
&\Leftrightarrow\exists x\in X,\ (y\in B\land f(x)=y)\\
&\Leftrightarrow y\in B\land(\exists x\in X,\ f(x)=y)\\
&\Leftrightarrow y\in B\land y\in f(X)\\
&\Leftrightarrow y\in B\cap f(X).
\end{aligned}
$$

**정리 4.** 상과 역상으로 단사성·전사성 판정하기

함수 $f\colon X\to Y$에 대해 다음이 성립한다.

$$
\begin{aligned}
f\text{가 단사}
&\iff (\forall A\subseteq X)\,[f^{-1}(f(A))=A],\\
f\text{가 전사}
&\iff (\forall B\subseteq Y)\,[f(f^{-1}(B))=B].
\end{aligned}
$$

따라서 $f$가 **전단사**일 필요충분조건은 두 등식이 각각 모든 $A\subseteq X$와 모든 $B\subseteq Y$에 대해 성립하는 것이다. 전단사인 경우에는 원소에 대한 역함수도 존재하며, $f$와 역함수를 어느 순서로 합성하든 해당 집합의 항등함수가 된다.

1. 상과 역상의 정의

$A\subseteq X$, $B\subseteq Y$에 대해

$$
\begin{aligned}
f(A)&=\{y\in Y:(\exists a\in A)\,[f(a)=y]\},\\
f^{-1}(B)&=\{x\in X:f(x)\in B\}.
\end{aligned}
$$

여기서 $f^{-1}(B)$는 **집합 $B$의 역상**이다. 이 연산은 임의의 함수 $f$에 대해 정의된다. 아래에서는 원소를 입력받는 역함수를 $g$로 표기한다.

2. 단사성 $\iff$ 모든 $A\subseteq X$에 대해 $f^{-1}(f(A))=A$

먼저 임의의 $x\in X$에 대해 두 정의를 차례로 펼치면

$$
\begin{aligned}
x\in f^{-1}(f(A))
&\iff f(x)\in f(A)\\
&\iff (\exists a\in A)\,[f(x)=f(a)].
\end{aligned}
\tag{1}
$$

즉, $f^{-1}(f(A))$에는 **$A$ 안의 '어떤 원소'와 '함숫값이 같은 모든 입력'** 이 들어간다. 특히 $x\in A$이면 $a=x$를 택할 수 있으므로 항상 $A\subseteq f^{-1}(f(A))$이다.

**정방향.** $f$가 단사라고 하자. 임의의 $A\subseteq X$와 $x\in X$에 대해

$$
\begin{aligned}
x\in f^{-1}(f(A))
&\iff (\exists a\in A)\,[f(x)=f(a)]\\
&\iff (\exists a\in A)\,[x=a]\\
&\iff x\in A.
\end{aligned}
$$

두 번째 동치의 정방향은 단사성이고, 역방향은 $x=a$이면 $f(x)=f(a)$라는 사실이다. 모든 $x\in X$에서 소속 조건이 동치이므로 $f^{-1}(f(A))=A$이다.

**역방향.** 모든 $A\subseteq X$에 대해 $f^{-1}(f(A))=A$라고 가정한다. 단사성을 보이기 위해 임의의 $x_1,x_2\in X$에 대해 $f(x_1)=f(x_2)$라고 하자. $A=\{x_2\}$를 택하면

$$
f(x_1)=f(x_2)
\iff f(x_1)\in f(\{x_2\})
\iff x_1\in f^{-1}(f(\{x_2\})).
$$

첫 번째 동치는 $f(\{x_2\})=\{f(x_2)\}$에서 따르고, 두 번째 동치는 역상의 정의에서 따른다. 이제 가정에 의해 $f^{-1}(f(\{x_2\}))=\{x_2\}$이므로 $x_1\in\{x_2\}$이다. 따라서 $x_1=x_2$이고 $f$는 단사다.

3. 전사성 $\iff$ 모든 $B\subseteq Y$에 대해 $f(f^{-1}(B))=B$

먼저 임의의 $y\in Y$에 대해 정의를 펼치면

$$
\begin{aligned}
y\in f(f^{-1}(B))
&\iff (\exists x\in f^{-1}(B))\,[f(x)=y]\\
&\iff (\exists x\in X)\,[f(x)\in B\land f(x)=y]\\
&\iff (y\in B)\land(\exists x\in X)\,[f(x)=y]\\
&\iff y\in B\cap f(X).
\end{aligned}
$$

세 번째 동치에서는 $f(x)=y$이므로 $f(x)\in B$와 $y\in B$가 같은 조건이라는 사실을 썼다. 따라서 **임의의 함수에 대해** 다음 식이 성립한다.

$$
f(f^{-1}(B))=B\cap f(X).
\tag{2}
$$

즉, $B$에서 역상을 취한 뒤 다시 상을 취하면 $B$의 원소 중 **실제로 $f$의 함숫값으로 나오는 원소**가 남는다.

**정방향.** $f$가 전사이면 $f(X)=Y$이다. 따라서 임의의 $B\subseteq Y$에 대해 (2)로부터

$$
f(f^{-1}(B))=B\cap Y=B
$$

이다.

**역방향.** 모든 $B\subseteq Y$에 대해 $f(f^{-1}(B))=B$라고 가정한다. 특히 $B=Y$를 택하면

$$
Y=f(f^{-1}(Y))=f(X).
$$
마지막 등식은 모든 $x\in X$에 대해 $f(x)\in Y$이므로 $f^{-1}(Y)=X$라는 사실에서 따른다. 따라서 $f$는 전사다.

4. 전단사일 때의 역함수와 항등함수

$f$가 전단사라고 하자. 임의의 $y\in Y$에 대해 $f(x)=y$를 만족하는 $x\in X$가 **전사성에 의해 존재**하고 **단사성에 의해 유일**하다. 그러므로 그 유일한 원소를 $g(y)$로 두면 함수 $g\colon Y\to X$가 정의된다.

$$
g(y)=x\iff f(x)=y \qquad (x\in X,\ y\in Y).
$$

임의의 $x\in X$에 대해 $f(x)$의 유일한 원상은 $x$이므로

$$
(g\circ f)(x)=g(f(x))=x.
$$

따라서 $g\circ f=\operatorname{id}_X$이다. 또한 임의의 $y\in Y$에 대해 $g(y)$를 정의할 때 $f(g(y))=y$가 되도록 정했으므로

$$
(f\circ g)(y)=f(g(y))=y.
$$

따라서 $f\circ g=\operatorname{id}_Y$이다. 이 $g$가 $f$의 **역함수**다.

역으로, 어떤 $g\colon Y\to X$가 두 항등식을 만족한다고 하자. $f(x_1)=f(x_2)$이면 양변에 $g$를 적용하여 $x_1=x_2$를 얻으므로 $f$는 단사다. 또 모든 $y\in Y$에 대해 $f(g(y))=y$이므로 $g(y)$가 $y$의 원상이다. 따라서 $f$는 전사다.

| 적용 대상 | 전단사일 때 성립하는 항등식 |
|---|---|
| 원소 $x\in X$, $y\in Y$ | $g(f(x))=x$, $f(g(y))=y$ |
| 부분집합 $A\subseteq X$, $B\subseteq Y$ | $f^{-1}(f(A))=A$, $f(f^{-1}(B))=B$ |

두 수준의 관계는 $f^{-1}(B)=g(B)$로 표현된다. 실제로 $x\in f^{-1}(B)$이면 $f(x)\in B$이고 $x=g(f(x))$이므로 $x\in g(B)$이다. 반대로 $x=g(y)$인 $y\in B$가 있으면 $f(x)=y\in B$이므로 $x\in f^{-1}(B)$이다. 이처럼 전단사인 경우 **집합의 역상은 역함수로 취한 그 집합의 상**과 같다.

### 상–역상 사이의 수반 관계

모든 $A\subseteq X$, $B\subseteq Y$에 대해 다음이 성립한다.

$$f(A)\subseteq B\Leftrightarrow A\subseteq f^{-1}(B).$$

양변 모두 $\forall x\in A,\ (f(x)\in B)$와 동치이기 때문이다. 이를 포함순서 위의 수반 관계(adjunction)라 하며 $f_*\dashv f^*$로 표기한다.

## 7. 집합연산과 상·역상

첨수족 $(A_i)_{i\in I}$의 각 $A_i\subseteq X$, $(B_i)_{i\in I}$의 각 $B_i\subseteq Y$라고 하자. 빈 교집합은 각각 기준 집합 $X,Y$로 정의한다.

### 상 연산의 성질

$$\begin{aligned}
f\left(\bigcup_{i\in I}A_i\right)&=\bigcup_{i\in I}f(A_i),\\
f\left(\bigcap_{i\in I}A_i\right)&\subseteq\bigcap_{i\in I}f(A_i),\\
f(A_1\setminus A_2)&\supseteq f(A_1)\setminus f(A_2).
\end{aligned}$$

첫 번째 식의 증명: 임의의 $y\in Y$ 에 대해

$$
\begin{aligned}
y\in f\left(\bigcup_{i\in I}A_i\right)
&\Leftrightarrow
\exists x\in\bigcup_{i\in I}A_i,\ (y=f(x))\\
&\Leftrightarrow
\exists x\in X,\ \left(x\in\bigcup_{i\in I}A_i\land y=f(x)\right)\\
&\Leftrightarrow
\exists x\in X,\ \left((\exists i\in I,\ x\in A_i)\land y=f(x)\right)\\
&\Leftrightarrow
\exists x\in X,\ \exists i\in I,\ (x\in A_i\land y=f(x))\\
&\Leftrightarrow
\exists i\in I,\ \exists x\in X,\ (x\in A_i\land y=f(x))\\
&\Leftrightarrow
\exists i\in I,\ \exists x\in A_i,\ (y=f(x))\\
&\Leftrightarrow
\exists i\in I,\ (y\in f(A_i))\\
&\Leftrightarrow
y\in\bigcup_{i\in I}f(A_i).
\end{aligned}
$$

두 번째 식의 증명: 모든 $j\in I$에 대해 $\bigcap_{i\in I}A_i\subseteq A_j$이고 상 연산의 단조성으로 $f(\bigcap_i A_i)\subseteq f(A_j)$이다. 따라서 우변의 교집합에 포함된다. $I=\varnothing$인 경우에도 $f(X)\subseteq Y$이다.

임의의 $y\in Y$에 대해

$$
\begin{aligned}
y\in f\left(\bigcap_{i\in I}A_i\right)
&\Leftrightarrow
\exists x\in\bigcap_{i\in I}A_i,\ (y=f(x))\\
&\Leftrightarrow
\exists x\in X,\ \left(x\in\bigcap_{i\in I}A_i\land y=f(x)\right)\\
&\Leftrightarrow
\exists x\in X,\ \left((\forall i\in I,\ x\in A_i)\land y=f(x)\right)\\
&\Leftrightarrow
\exists x\in X,\ \forall i\in I,\ (x\in A_i\land y=f(x))\\
&\Rightarrow
\forall i\in I,\ \exists x\in X,\ (x\in A_i\land y=f(x))\\
&\Leftrightarrow
\forall i\in I,\ \exists x\in A_i,\ (y=f(x))\\
&\Leftrightarrow
\forall i\in I,\ (y\in f(A_i))\\
&\Leftrightarrow
y\in\bigcap_{i\in I}f(A_i).
\end{aligned}
$$

- $I$가 공집합이면 네번째 동치는 성립하지않고, $\Rightarrow$가 된다.

세 번째 식의 증명: $y\in f(A_1)\setminus f(A_2)$라면 $f(x)=y$인 $x\in A_1$가 존재한다. $y\notin f(A_2)$이므로 $x\notin A_2$이다. 따라서 $x\in A_1\setminus A_2$이며 $y\in f(A_1\setminus A_2)$이다.

임의의 $y\in Y$에 대해

$$
\begin{aligned}
y\in f(A_1)\setminus f(A_2)
&\Leftrightarrow y\in f(A_1)\land y\notin f(A_2)\\
&\Leftrightarrow
(\exists x\in A_1,\ y=f(x))
\land
\neg(\exists z\in A_2,\ y=f(z))\\
&\Leftrightarrow
(\exists x\in A_1,\ y=f(x))
\land
(\forall z\in A_2,\ y\neq f(z))\\
&\Leftrightarrow
\exists x\in A_1,\ \left(y=f(x)\land
\forall z\in A_2,\ y\neq f(z)\right)\\
&\Leftrightarrow
\exists x\in A_1,\ \left(y=f(x)\land
\forall z\in A_2,\ f(x)\neq f(z)\right)\\
&\Rightarrow
\exists x\in A_1,\ \left(y=f(x)\land
\forall z\in A_2,\ x\neq z\right)\\
&\Leftrightarrow
\exists x\in A_1,\ (y=f(x)\land x\notin A_2)\\
&\Leftrightarrow
\exists x\in A_1\setminus A_2,\ (y=f(x))\\
&\Leftrightarrow
y\in f(A_1\setminus A_2).
\end{aligned}
$$

### 단사성과 교집합·차집합의 보존

**정리 5.** $f$가 단사이고 $I\ne\varnothing$이면

$$f\left(\bigcap_{i\in I}A_i\right)=\bigcap_{i\in I}f(A_i).$$

증명: 우변에 속하는 $y$를 택하고 $i_0\in I$를 하나 고른다. $y\in f(A_{i_0})$이므로 $f(x_0)=y$인 $x_0\in A_{i_0}$가 존재한다. 임의의 $i\in I$에 대해 $y\in f(A_i)$이므로 $f(x)=y$인 $x\in A_i$가 존재한다. 단사성에 의해 $x=x_0$이므로 $x_0\in A_i$이다. 따라서 $x_0\in\bigcap_i A_i$이고 $y\in f(\bigcap_i A_i)$이다. 반대 포함관계는 항상 성립하므로 등호를 얻는다. 이 증명에는 선택공리가 필요하지 않다.

$I=\varnothing$인 경우는 $f(X)=Y$와 동치이므로 단사성만으로는 충분하지 않다.

**정리 6.** $f$가 단사이면

$$f(A_1\setminus A_2)=f(A_1)\setminus f(A_2).$$

증명: $y\in f(A_1\setminus A_2)$이면 $f(x)=y$인 $x\in A_1\setminus A_2$가 존재한다. 따라서 $y\in f(A_1)$이다. 만약 $y\in f(A_2)$라면 $f(t)=y$인 $t\in A_2$가 존재한다. 단사성에 의해 $t=x$이므로 $x\in A_2$라는 모순이 생긴다. 따라서 $y\notin f(A_2)$이다. 반대 포함관계는 항상 성립한다.

역으로 모든 두 부분집합에 대해 교집합의 등호가 성립하거나, 모든 두 부분집합에 대해 차집합의 등호가 성립한다면 $f$는 단사이다. $x_1\ne x_2$인데 $f(x_1)=f(x_2)$인 경우 $A_1=\{x_1\}$, $A_2=\{x_2\}$를 택하면 두 등호 모두 성립하지 않기 때문이다.

### 역상 연산의 성질

역상은 단사성이나 전사성에 대한 추가 조건 없이 모든 합집합과 교집합, 차집합, 여집합을 보존한다.

$$\begin{aligned}
f^{-1}\left(\bigcup_{i\in I}B_i\right)&=\bigcup_{i\in I}f^{-1}(B_i),\\
f^{-1}\left(\bigcap_{i\in I}B_i\right)&=\bigcap_{i\in I}f^{-1}(B_i),\\
f^{-1}(B_1\setminus B_2)&=f^{-1}(B_1)\setminus f^{-1}(B_2),\\
f^{-1}(Y\setminus B)&=X\setminus f^{-1}(B).
\end{aligned}$$

교집합의 증명:

$$\begin{aligned}
x\in f^{-1}\left(\bigcap_{i\in I}B_i\right)
&\Leftrightarrow f(x)\in\bigcap_{i\in I}B_i\\
&\Leftrightarrow\forall i\in I,\ (f(x)\in B_i)\\
&\Leftrightarrow\forall i\in I,\ (x\in f^{-1}(B_i))\\
&\Leftrightarrow x\in\bigcap_{i\in I}f^{-1}(B_i).
\end{aligned}$$

여집합의 경우 $x\in X$ 에 대해 $f(x)\in Y$ 이므로

$$
x\in f^{-1}(Y\setminus B)
\iff f(x)\notin B
\iff x\notin f^{-1}(B)
\iff x\in X\setminus f^{-1}(B).
$$

빈 첨수족에서도 $f^{-1}(\varnothing)=\varnothing$, $f^{-1}(Y)=X$이므로 성립한다.

나머지 식은 각각 존재기호, 논리곱과 부정, 부정의 정의를 사용하여 같은 방식으로 증명한다.

### 합성함수의 상과 역상

$g:Y\to Z$에 대해 $A\subseteq X$, $C\subseteq Z$이면

$$\begin{aligned}
(g\circ f)(A)&=g(f(A)),\\
(g\circ f)^{-1}(C)&=f^{-1}(g^{-1}(C)).
\end{aligned}$$

역상 연산의 합성에서는 원래 함수의 합성 순서가 역전된다. 이는 역함수의 존재와 무관하게 성립한다.

### 반례

$X=\{1,2\}$, $Y=\{0,1\}$이고 $f(1)=f(2)=0$, $A_1=\{1\}$, $A_2=\{2\}$라 하면

$$\begin{aligned}
f(A_1\cap A_2)&=\varnothing\subsetneq\{0\}=f(A_1)\cap f(A_2),\\
f(A_1\setminus A_2)&=\{0\}\supsetneq\varnothing=f(A_1)\setminus f(A_2).
\end{aligned}$$

즉 상 연산은 합집합은 항상 보존하지만 교집합과 차집합은 일반적으로 보존하지 않는다.

## 8. 함수와 동치관계

함수 $f:X\to Y$에 의해 다음 동치관계를 정의할 수 있다.

$$x\sim_f x'\Leftrightarrow f(x)=f(x').$$

각 동치류는 같은 함수값에 대응하는 입력들의 집합, 즉 섬유(fiber)이다.

$$[x]_{\sim_f}=f^{-1}(\{f(x)\}).$$

몫집합 $X/{\sim_f}$에서 치역 $f(X)$로 가는 함수 $[x]_{\sim_f}\mapsto f(x)$는 잘 정의된 전단사이다. 이 사실은 함수의 동일한 출력을 갖는 입력들을 하나로 묶으면 치역과 일대일 대응하는 집합을 얻는다는 의미이다.

확률론에서는 확률변수도 가측함수(measurable function)로 정의한다. 확률공간 $(\Omega,\mathcal F,\mathbb P)$에서 실수값 확률변수 $U$의 분포는 보렐집합 $B$에 대해 $\mathbb P_U(B)=\mathbb P(U^{-1}(B))$로 정의한다. 이때 역상 $U^{-1}(B)=\{\omega\in\Omega\mid U(\omega)\in B\}$은 역함수의 존재를 요구하지 않는다.

## 9. 전단사와 기수 (Bijection and cardinality)

이 절에서는 $\mathbb N=\{1,2,3,\ldots\}$로 정의한다.

**정리 7.** $|\mathbb Z|=|\mathbb N|$이다.

증명: 다음 함수 $f:\mathbb Z\to\mathbb N$을 정의한다.

$$f(x)=\begin{cases}2x+1&x\ge0,\\-2x&x<0.\end{cases}$$

단사성: $f(x_1)=f(x_2)$라고 가정한다. 두 원소가 모두 음이 아니면 $2x_1+1=2x_2+1$이므로 $x_1=x_2$이다. 모두 음수이면 $-2x_1=-2x_2$이므로 $x_1=x_2$이다. 한 원소만 음수이면 한 함수값은 짝수이고 다른 함수값은 홀수이므로 같을 수 없다. 따라서 단사이다.

전사성: 모든 $n\in\mathbb N$은 홀수 또는 짝수이다. 홀수 $n=2k+1$ ($k\ge0$)이면 $f(k)=n$이고, 짝수 $n=2k$ ($k\ge1$)이면 $f(-k)=n$이다. 따라서 전사이다.

그러므로 $f$는 전단사이며 $|\mathbb Z|=|\mathbb N|=\aleph_0$이다. 역함수는

$$f^{-1}(n)=\begin{cases}(n-1)/2&n\text{이 홀수},\\-n/2&n\text{이 짝수}.\end{cases}$$

**정리 8.** 양의 짝수 집합 $\mathbb N_e=\{2,4,6,\ldots\}$은 $\mathbb N$과 등기수이다.

증명: $g:\mathbb N\to\mathbb N_e$, $g(n)=2n$의 역함수 $g^{-1}(m)=m/2$가 존재하므로 전단사이다.

## 10. 연습문제

1. $X=\{1,2,3,4\}$에서 $X$로의 항등함수, 상수함수, 전단사 및 전체 함수의 개수를 구한다.
2. 다음 함수에 대해 $f(\{-5,2,4\})$와 $f^{-1}(\{-1,3,7\})$을 구한다.

   $$f:\mathbb R\to\mathbb R,\qquad f(x)=\begin{cases}x^2-5&x\ge1,\\3-2x&x<1.\end{cases}$$

3. 함수 $f:X\to Y$와 $A,C\subseteq X$, $B\subseteq Y$에 대해 다음 명제가 일반적으로 거짓임을 보이는 반례를 구한다.
   - $B\ne\varnothing\Rightarrow f^{-1}(B)\ne\varnothing$.
   - $f(X)=Y$.
   - $f^{-1}(f(A))=A$.
   - $f(f^{-1}(B))=B$.
   - $f(A\cap C)=f(A)\cap f(C)$.
   - $f(A\setminus C)=f(A)\setminus f(C)$.
4. 양의 짝수 집합과 자연수 집합 사이의 전단사를 직접 구성한다.

### 풀이 및 정답

1. 항등함수는 $1$개, 상수함수는 $4$개, 전단사는 $4!=24$개이며 전체 함수는 $4^4=256$개이다.
2. $f(-5)=13$, $f(2)=-1$, $f(4)=11$이므로 $f(\{-5,2,4\})=\{-1,11,13\}$이다. 역상은 각 함수식의 적용 범위를 확인하여 계산한다.

   $$\begin{aligned}
   f^{-1}(\{-1\})&=\{2\},\\
   f^{-1}(\{3\})&=\{0,\sqrt8\},\\
   f^{-1}(\{7\})&=\{-2,\sqrt{12}\}.
   \end{aligned}$$

   따라서 $f^{-1}(\{-1,3,7\})=\{-2,0,2,\sqrt8,\sqrt{12}\}$이다.
3. $X=\{1,2\}$, $Y=\{0,1\}$, $f(1)=f(2)=0$, $A=\{1\}$, $C=\{2\}$, $B=\{1\}$로 두면 여섯 명제 모두 성립하지 않는다. 특히 $f(X)=\{0\}$, $f^{-1}(B)=\varnothing$, $f^{-1}(f(A))=X$이고, 교집합 및 차집합의 반례는 7절에서 확인할 수 있다.
4. 정리 8을 참조한다.

## 참고문헌

- Dan Sloughter, *A Primer of Real Analysis*, [1.2 Functions](https://math.libretexts.org/Bookshelves/Analysis/A_Primer_of_Real_Analysis_%28Sloughter%29/01%3A_Fundamentals/1.02%3A_Functions).
- Gerardo A. Lafferriere, Beatriz Lafferriere, Nguyen, *Introduction to Mathematical Analysis I*, [1.2 Functions](https://math.libretexts.org/Bookshelves/Analysis/Introduction_to_Mathematical_Analysis_I_%28Lafferriere_Lafferriere_and_Nguyen%29/01%3A_Tools_for_Analysis/1.2%3A_Functions).
- Alan Doerr and Kenneth Levasseur, *Applied Discrete Structures*, [7.3 Function Composition](https://math.libretexts.org/Bookshelves/Combinatorics_and_Discrete_Mathematics/Applied_Discrete_Structures_%28Doerr_and_Levasseur%29/07%3A_Functions/7.03%3A_Function_Composition).
