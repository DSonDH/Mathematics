# 명제논리와 집합론 (Propositional Logic and Set Theory)

## 0. 용어정리

**공리·정의·정리는 수학 체계에서 맡는 역할을 나타낸다. 법칙·성질·원리는 주로 내용이나 쓰임을 나타낸다.** 따라서 하나의 문장이 동시에 ‘정리’이자 ‘법칙’일 수 있다. 집합의 드모르간 법칙이 그 예다.

| 용어 | 뜻 | 예 |
|---|---|---|
| **기본 기호** | 주어진 이론의 언어에서 출발점으로 삼는 기호다. | 통상적인 ZF 집합론에서 $\in$은 기본 관계 기호다. |
| **공리** | 주어진 이론에서 증명의 출발점으로 채택한 문장이다. | 외연성 공리는 같은 원소를 가진 두 집합이 같다고 말한다. |
| **정의** | 새 기호나 용어가 무엇을 뜻하는지 정한다. | $A\subseteq B$는 $\forall x,(x\in A\Rightarrow x\in B)$를 뜻한다. |
| **가정** | 특정 명제나 증명에서 전제로 두는 조건이다. | “$I\ne\varnothing$라 하자”는 해당 명제의 가정이다. |
| **명제** | 참·거짓을 판단할 수 있는 진술이다. 교재에서 ‘명제 1.2’처럼 붙이면 증명하여 제시하는 결과를 뜻하기도 한다. | “모든 집합 $A,B$에 대해 $A\cap B\subseteq A$이다.” |
| **정리** | 공리와 추론 규칙을 바탕으로 증명된 결과다. 수학 글에서는 주요 결과에 주로 붙이는 이름이다. | 집합의 포함관계에 대한 칸토어–베른슈타인 정리처럼 명명된 결과가 있다. |
| **보조정리** | 다른 결과의 증명에 사용하기 위해 제시한 결과다. | 두 집합의 등식을 증명할 때 쓰는 양방향 포함 기준이다. |
| **따름정리** | 앞에서 증명한 결과로부터 비교적 직접적으로 따라오는 결과다. | 일반화된 드모르간 법칙에서 $I=\{1,2\}$로 두면 두 집합에 대한 법칙을 얻는다. |
| **증명** | 전제에서 결론이 도출되는 이유를 정당한 추론 단계로 제시한 것이다. | 임의의 $x$에 대해 양변의 소속 조건이 동치임을 보인 뒤 외연성 공리를 적용한다. |
| **추측** | 참이라고 제안되었으며 증명이 알려지지 않은 명제다. | 골드바흐 추측이 그 예다. |

‘정리’, ‘명제’, ‘보조정리’, ‘따름정리’ 사이에는 엄밀성의 등급 차이가 없다. 같은 결과도 한 글에서는 보조정리로, 다른 글에서는 주요 정리로 다룰 수 있다. 

> **주어진 이론에서 어떤 명제를 정리로 주장하려면, 그 이론의 공리와 추론 규칙으로부터 도출됨을 보여야 한다.**
>
>| 구분 | 증명에서 맡는 역할 |
>|---|---|
>| **공리** | 해당 이론에서 출발점으로 채택한다. 다른 이론이나 다른 공리계에서는 같은 문장이 증명될 수도 있다. |
>| **정의** | 용어나 기호의 뜻을 정한다. 정의가 가리키는 대상의 존재나 유일성은 별도의 증명 대상이 될 수 있다. |
>| **가정** | 특정 증명에서 전제로 둔다. “$P$이면 $Q$이다”를 증명할 때는 $P$를 가정하고 그 아래에서 $Q$를 도출한다. |
>| **추론 규칙** | 어떤 문장들에서 어떤 문장을 도출할 수 있는지 정한다. 각 증명에서는 그 규칙을 적용한다. |
>| **정리·보조정리·따름정리** | 도출해야 하는 결과다. 이미 증명된 결과는 그 증명을 매번 반복하지 않고 인용할 수 있다. |
>
>같은 ‘법칙’도 **어느 이론에서 무엇을 하느냐**에 따라 역할이 달라진다. 예를 들어 결합법칙 $(a*b)*c=a*(b*c)$은 군을 정의할 때 연산 $*$에 요구하는 조건이다. 한편 구체적인 연산 $\cup$이 결합법칙을 만족한다는 진술은 합집합의 정의에서 증명한다.
>
>또한 **증명의 대상이 된다는 것**과 **주어진 공리계에서 증명할 수 있다는 것**은 구분된다. 어떤 명제는 그 공리계에서 명제 자체도, 그 부정도 증명할 수 없다. 이때 그 명제가 해당 공리계로부터 **독립**이라고 한다.

**법칙·성질·원리·항등식**

| 용어 | 무엇을 나타내는가 | 예 |
|---|---|---|
| **성질** | 대상이나 연산이 만족하는 조건이다. | 합집합 연산의 교환성은 모든 $A,B$에 대해 $A\cup B=B\cup A$라는 성질이다. |
| **법칙** | 일반적으로 성립하는 관계에 붙이는 이름이다. 연산 사이의 관계나 논리적 동치에 자주 쓰인다. | 분배법칙, 드모르간 법칙이다. |
| **원리** | 기본 명제나 여러 증명에 반복해서 쓰이는 명제 또는 추론 방식에 붙이는 이름이다. | 배중률, 수학적 귀납법의 원리 등이 있다. |
| **항등식** | 변수의 허용 범위에서 모든 값에 대해 성립하는 등식이다. | $A\cap A=A$는 모든 집합 $A$에 대해 성립하는 항등식이다. |
| **추론 규칙** | 어떤 문장들로부터 어떤 문장을 도출해도 되는지를 정한다. | $P$와 $P\Rightarrow Q$에서 $Q$를 도출하는 전건긍정이다. |

특히 **같은 성질도 맥락에 따라 역할이 달라진다.** 임의의 이항연산 $*$에 대해 $a*b=b*a$를 만족한다는 조건은 *교환성의 정의*다. 구체적인 연산 $\cup$이 그 조건을 만족한다는 진술은 *증명할 명제*다. 같은 내용을 이름으로 부를 때에는 *합집합의 교환법칙*이라고 한다.

**드모르간 법칙의 증명에 적용하기**

$$
X\setminus\left(\bigcup_{i\in I}A_i\right)
=\bigcap_{i\in I}(X\setminus A_i)
$$

이 등식에서 각 단계의 근거는 다음과 같다.

1. **정의를 펼친다.** $x\in X$를 고정하면, $x\in X\setminus\bigcup_{i\in I}A_i$는 $x\notin\bigcup_{i\in I}A_i$를 뜻한다. 합집합의 정의를 적용하면 이는 $\neg[(\exists i\in I)(x\in A_i)]$가 된다.
2. **논리적 동치를 적용한다.** $\neg[(\exists i\in I)(x\in A_i)]$는 $(\forall i\in I)(x\notin A_i)$와 동치다. 여기서 쓰인 것은 **양화사 부정 법칙**이다.
3. **정의로 되돌아간다.** $x\in X$이므로 $(\forall i\in I)(x\notin A_i)$는 $(\forall i\in I)(x\in X\setminus A_i)$와 동치다. 이는 교집합의 정의에 따라 $x\in\bigcap_{i\in I}(X\setminus A_i)$를 뜻한다.
4. **외연성 공리를 적용한다.** 양변은 $X$의 부분집합이고 모든 $x\in X$에 대해 소속 조건이 동치이므로, 두 집합은 같다. 

## 1. 명제논리 (Propositional logic)

### 명제와 논리연산

명제(proposition)는 참(true) 또는 거짓(false)의 진릿값을 갖는 서술이다. 고전 명제논리에서는 참을 $\top$ 또는 $1$, 거짓을 $\bot$ 또는 $0$으로 나타낸다.

| 연산 | 기호 | 의미 |
|---|---|---|
| 부정(negation) | $\neg p$ | $p$가 거짓이다. |
| 논리곱(conjunction) | $p\land q$ | $p$와 $q$가 모두 참이다. |
| 논리합(disjunction) | $p\lor q$ | $p$와 $q$ 중 적어도 하나가 참이다. |
| 조건문(conditional) | $p\to q$ | $p$가 참이고 $q$가 거짓일 때만 거짓이다. |
| 쌍조건문(biconditional) | $p\leftrightarrow q$ | 두 명제의 진릿값이 같을 때 참이다. |

### 논리적 함의와 동치

- 항진식(tautology): 모든 진릿값 배정에서 참인 논리식이다.
- 논리적 함의(logical implication): $p\to q$가 항진식일 때 $p$가 $q$를 논리적으로 함의한다고 하며, $p\Rightarrow q$로 표기한다. 이때 $p$는 $q$의 충분조건(sufficient condition), $q$는 $p$의 필요조건(necessary condition)이다.
- 논리적 동치(logical equivalence): $p\leftrightarrow q$가 항진식일 때 $p\Leftrightarrow q$ 또는 $p\equiv q$로 표기한다. 이때 두 명제는 서로의 필요충분조건(necessary and sufficient condition)이다. 영어로 if and only if(iff)라 한다.

여기서는 $\to,\leftrightarrow$를 논리식 내부의 연결사로, $\Rightarrow,\Leftrightarrow$를 논리적 함의와 동치를 나타내는 표기로 구분한다. 문헌마다 표기 관례는 다를 수 있다.

$$
\begin{aligned}
(p\to q)&\equiv(\neg p\lor q),
(p\leftrightarrow q)&\equiv(p\to q)\land(q\to p),
(p\to q)&\equiv(\neg q\to\neg p).
\end{aligned}
$$

### 논리연산의 주요 성질

| 법칙 | 논리적 동치 |
|---|---|
| 멱등법칙(Idempotent laws) | $p\land p\equiv p$, $p\lor p\equiv p$ |
| 교환법칙(Commutative laws) | $p\land q\equiv q\land p$, $p\lor q\equiv q\lor p$ |
| 결합법칙(Associative laws) | $(p\land q)\land r\equiv p\land(q\land r)$, $(p\lor q)\lor r\equiv p\lor(q\lor r)$ |
| 분배법칙(Distributive laws) | $p\land(q\lor r)\equiv(p\land q)\lor(p\land r)$, $p\lor(q\land r)\equiv(p\lor q)\land(p\lor r)$ |
| 드모르간 법칙(De Morgan's laws) | $\neg(p\land q)\equiv\neg p\lor\neg q$, $\neg(p\lor q)\equiv\neg p\land\neg q$ |

멱등성은 모든 논리연산의 성질이 아니다. 예를 들어 NOR 연산은 $p\downarrow p\equiv\neg p$이므로 멱등적이지 않다. 위 법칙은 해당 연산의 진리표로 검증할 수 있다.


### 원명제·역·이·대우·부정

**역·이·대우는 조건명제의 방향을 정확히 읽고, 무엇을 증명해야 하는지 결정하는 데 중요하다.** 원명제를 증명하려면 그 **대우**를 증명해도 된다. 필요충분조건을 증명하려면 **원명제와 역**에 해당하는 두 함의가 모두 성립해야 한다. 

조건명제 $P\Rightarrow Q$에서 $P$는 가정, $Q$는 결론이다.

| 구분 | 식 | 만드는 방법 |
|---|---|---|
| 원명제 | $P\Rightarrow Q$ | $P$이면 $Q$이다. |
| 역 | $Q\Rightarrow P$ | 가정과 결론을 바꾼다. |
| 이 | $\neg P\Rightarrow\neg Q$ | 가정과 결론을 각각 부정한다. |
| 대우 | $\neg Q\Rightarrow\neg P$ | 가정과 결론을 바꾸고 각각 부정한다. |
| 원명제의 부정 | $P\land\neg Q$ | 가정은 성립하고 결론은 실패한다고 주장한다. |

고전논리에서 항상 성립하는 동치는 두 쌍이다.

$$
\underbrace{(P\Rightarrow Q)\iff(\neg Q\Rightarrow\neg P)}_{\text{원명제와 대우}},
\qquad
\underbrace{(Q\Rightarrow P)\iff(\neg P\Rightarrow\neg Q)}_{\text{역과 이}}.
$$

첫 번째 동치는 두 명제의 **거짓이 되는 조건**을 비교하면 바로 보인다. $P\Rightarrow Q$가 거짓인 경우는 $P$가 참이고 $Q$가 거짓인 경우뿐이다. $\neg Q\Rightarrow\neg P$도 $\neg Q$가 참이고 $\neg P$가 거짓일 때, 즉 정확히 같은 경우에 거짓이다. 두 번째 동치는 **이가 역의 대우**이므로 성립한다. 

**집합의 포함관계에서 대우가 쓰이는 방식**

$A,B\subseteq X$이고 $A\subseteq B$라고 하자. 포함관계의 정의를 펼쳐 **각 $x\in X$에 대한 함의**를 얻는다.

$$
\begin{aligned}
A\subseteq B
&\iff (\forall x\in X)\,[x\in A\Rightarrow x\in B]\\
&\iff (\forall x\in X)\,[x\notin B\Rightarrow x\notin A]\\
&\iff X\setminus B\subseteq X\setminus A.
\end{aligned}
$$

두 번째 줄에서 **전칭 범위는 그대로 두고 괄호 안 함의의 대우를 취했다.** 마지막 줄은 $x\in X$에서 $x\notin B$가 $x\in X\setminus B$와 동치라는 정의를 쓴 것이다. 이 한 줄씩의 동치로 앞에서 푼 1.4절 4(c)의 양방향이 모두 증명된다. 

같은 식에서 **역**을 취하면 $(\forall x\in X)[x\in B\Rightarrow x\in A]$, 즉 $B\subseteq A$가 된다. **이**를 취하면 $(\forall x\in X)[x\notin A\Rightarrow x\notin B]$, 즉 $X\setminus A\subseteq X\setminus B$가 된다. 예를 들어 $X=B=\{1,2\}$, $A=\{1\}$이면 원명제와 대우는 참이고, 역과 이는 $x=2$에서 실패한다.

증명을 읽을 때는 **가정 $P$에서 결론 $Q$로 가는지**, **결론의 부정 $\neg Q$에서 가정의 부정 $\neg P$로 가는지**, **결론 $Q$에서 가정 $P$로 돌아가는지**를 확인하면 된다. 각각 직접증명, 대우증명, 역의 증명에 해당한다.

## 2. 집합 (Set)

집합(set)은 서로 구별되는 대상들을 원소(element)로 갖는 수학적 대상이다. 공리적 집합론에서는 집합과 소속관계를 기본 개념으로 다룬다.

- 소속관계(membership): $x\in A$는 $x$가 집합 $A$의 원소임을 뜻한다. $x\notin A$는 그 부정이다.
- 외연성(extensionality): 두 집합은 정확히 같은 원소를 가질 때 동일하다.

$$A=B\Leftrightarrow\forall x,\ (x\in A\leftrightarrow x\in B).$$

집합에서 원소의 나열 순서와 중복은 집합의 동일성에 영향을 주지 않는다. 예를 들어 $\{1,2,2\}=\{2,1\}$이다.

### 전칭기호와 존재기호 (Quantifiers)

$P(x)$는 변수 $x$에 의존하는 술어(predicate)라 하며, 변수를 지정하거나 양화하면 진릿값을 갖는 명제를 얻을 수 있다.

- 전칭기호(universal quantifier) $\forall$: $\forall x\in A\ ,P(x)$는 모든 $x\in A$에 대해 $P(x)$가 참임을 뜻한다.
- 존재기호(existential quantifier) $\exists$: $\exists x\in A\ ,P(x)$는 $P(x)$가 참인 $x\in A$가 적어도 하나 존재함을 뜻한다.
- 유일존재기호(unique existence quantifier) $\exists!$: $\exists!x\in A\ ,P(x)$는 그러한 원소가 정확히 하나 존재함을 뜻한다.

제한된 양화는 다음과 같이 표현한다.

$$
\begin{aligned}
\forall x\in A\ ,P(x)&\equiv\forall x,\ (x\in A\to P(x)) \\
\exists x\in A\ ,P(x)&\equiv\exists x,\ (x\in A\land P(x)).
\end{aligned}
$$

양화된 명제의 부정은 다음과 같다.

$$
\begin{aligned}
\neg(\forall x\in A\ ,P(x))&\equiv\exists x\in A, \neg P(x) \\
\neg(\exists x\in A\ ,P(x))&\equiv\forall x\in A, \neg P(x).
\end{aligned}
$$

$A=\varnothing$이면 전칭명제는 공허하게 참(vacuously true)이고, 존재명제는 거짓이다. 또한 일반적으로 $\forall x\exists y\ ,P(x,y)$와 $\exists y\forall x\ ,P(x,y)$는 동치가 아니다.

### 집합 사이의 관계

- 공집합(empty set): 원소가 없는 유일한 집합이며 $\varnothing$ 또는 $\{\}$로 표기한다.
- 부분집합(subset), 포함관계(inclusion):

  $$A\subseteq B\Leftrightarrow\forall x,\ (x\in A\to x\in B).$$
  - 소속관계 $\in$과 포함관계 $\subseteq$는 서로 다른 관계이다.   
    - 예를 들어 $1\in\{1,2\}$이고 $\{1\}\subseteq\{1,2\}$이다.
    - 즉, 포함은 한 원소가 포함되는것, 속함은 한 집합이 포함되는것.

- 진부분집합(proper subset): $A\subsetneq B\Leftrightarrow(A\subseteq B\land A\ne B)$이다.
- 서로소(disjoint): $A\cap B=\varnothing$인 두 집합을 서로소라 한다.


모든 집합 $A$에 대해 $\varnothing\subseteq A$이며, 외연성에 의해 다음이 성립한다.

$$A=B\Leftrightarrow(A\subseteq B\land B\subseteq A).$$

### 집합의 기본 연산 (Set operations)

- 합집합(union): $A\cup B=\{x\mid x\in A\lor x\in B\}$이다.
- 교집합(intersection): $A\cap B=\{x\mid x\in A\land x\in B\}$이다.
- 차집합(set difference): $A\setminus B=\{x\in A\mid x\notin B\}$이다.
- 여집합(complement): 전체집합 $U$와 $A\subseteq U$에 대해 $A^c=U\setminus A$이다. 여집합은 기준 집합에 상대적인 개념이다.
- 멱집합(power set): $\mathcal P(A)=\{B\mid B\subseteq A\}$이다.

예를 들어 $A=\{1,2,3\}$, $B=\{3,4,5\}$이면 $A\cup B=\{1,2,3,4,5\}$, $A\cap B=\{3\}$, $A\setminus B=\{1,2\}$이다. $U=\{1,2,3,4\}$와 $C=\{1,3\}$에 대해 $C^c=\{2,4\}$이다.

### 집합연산의 주요 성질

이 절에서 $A,B,C\subseteq U$라 한다.

| 법칙 | 집합 항등식 |
|---|---|
| 멱등법칙 | $A\cup A=A$, $A\cap A=A$ |
| 교환법칙 | $A\cup B=B\cup A$, $A\cap B=B\cap A$ |
| 결합법칙 | $(A\cup B)\cup C=A\cup(B\cup C)$, $(A\cap B)\cap C=A\cap(B\cap C)$ |
| 항등원 성질 | $A\cup\varnothing=A$, $A\cap U=A$ |
| 흡수원소 성질 | $A\cup U=U$, $A\cap\varnothing=\varnothing$ |
| 흡수법칙(Absorption laws) | $A\cup(A\cap B)=A$, $A\cap(A\cup B)=A$ |
| 분배법칙 | $A\cap(B\cup C)=(A\cap B)\cup(A\cap C)$, $A\cup(B\cap C)=(A\cup B)\cap(A\cup C)$ |
| 여집합 법칙 | $A\cup A^c=U$, $A\cap A^c=\varnothing$, $(A^c)^c=A$ |

드모르간 법칙은 다음과 같다.

$$
\begin{aligned}
(A\cup B)^c&=A^c\cap B^c,
(A\cap B)^c&=A^c\cup B^c.
\end{aligned}
$$

증명은 외연성과 명제논리의 드모르간 법칙을 이용한다. 임의의 $x\in U$에 대해

$$
\begin{aligned}
x\in(A\cup B)^c
&\Leftrightarrow\neg(x\in A\lor x\in B)\\
&\Leftrightarrow x\notin A\land x\notin B\\
&\Leftrightarrow x\in A^c\cap B^c.
\end{aligned}
$$

따라서 $(A\cup B)^c=A^c\cap B^c$이다. 다른 항등식도 동일한 방식으로 증명한다.

### 정리. 합집합과 교집합의 단조성

집합 $A,B,C,D$가 $A\subseteq B$, $C\subseteq D$를 만족하면 다음이 성립한다.

$$
A\cup C\subseteq B\cup D,
\qquad
A\cap C\subseteq B\cap D.
$$

즉, **두 입력 집합을 각각 포함관계의 의미에서 키우면, 합집합과 교집합의 결과도 기존 결과를 포함한다.**

**증명**

포함관계의 정의에 따라 임의의 $x$에 대해 $x\in A\Rightarrow x\in B$이고, $x\in C\Rightarrow x\in D$이다. 이를 합집합과 교집합의 원소 조건에 각각 적용한다.

$$
\begin{aligned}
x\in A\cup C
&\iff (x\in A)\lor(x\in C)\\
&\Rightarrow (x\in B)\lor(x\in D)\\
&\iff x\in B\cup D.
\end{aligned}
$$

합집합의 경우 왼쪽의 두 소속 조건 중 **성립하는 조건**을 오른쪽으로 옮긴다.

$$
\begin{aligned}
x\in A\cap C
&\iff (x\in A)\land(x\in C)\\
&\Rightarrow (x\in B)\land(x\in D)\\
&\iff x\in B\cap D.
\end{aligned}
$$

교집합의 경우 왼쪽의 두 소속 조건이 **모두 성립**하므로 각각을 오른쪽으로 옮긴다. 두 함의가 모든 $x$에 대해 성립하므로 원하는 포함관계를 얻는다.

**예제**  
$A\subseteq B$이라하고 $B\subseteq B$이므로, 합집합의 단조성을 적용하면
$$
A\cup B\subseteq B\cup B=B
$$
를 얻는다. 마지막 등식은 합집합의 **멱등법칙** $B\cup B=B$이다. 또한 합집합의 정의로 $B\subseteq A\cup B$이므로, 양방향 포함에서 $A\cup B=B$가 따라온다.

## 3. 집합족 (Family of sets)

집합족은 각 원소가 집합인 집합이다. 예를 들어 $\mathcal P(\{1,2\})=\{\varnothing,\{1\},\{2\},\{1,2\}\}$이다.

첨수족(indexed family)은 첨수집합(index set) $I$의 각 $i$에 집합 $A_i$를 대응시킨 족이며, $(A_i)_{i\in I}$로 표기한다. 엄밀히는 $i\mapsto A_i$라는 함수로 이해할 수 있다. 서로 다른 첨수가 같은 집합에 대응할 수도 있다. 따라서 첨수족은 그 상(image)인 집합족 $\{A_i\mid i\in I\}$와 구별한다.

### 집합족의 연산

집합족 $\mathcal F$의 합집합과, $\mathcal F\ne\varnothing$일 때의 교집합은 다음과 같다.

$$
\begin{aligned}
\bigcup\mathcal F&=\{x\mid\exists A\in\mathcal F,\ (x\in A)\},
\bigcap\mathcal F&=\{x\mid\forall A\in\mathcal F,\ (x\in A)\}.
\end{aligned}
$$

첨수족 $(A_i)_{i\in I}$에 대해서는 다음과 같이 표기한다.

$$
\begin{aligned}
\bigcup_{i\in I}A_i&=\{x\mid\exists i\in I,\ (x\in A_i)\},
\bigcap_{i\in I}A_i&=\{x\mid\forall i\in I,\ (x\in A_i)\},\qquad I\ne\varnothing.
\end{aligned}
$$

예를 들어 $\mathcal F=\{\{1,2,3\},\{2,3,4\},\{2,3,5\}\}$이면 $\bigcup\mathcal F=\{1,2,3,4,5\}$, $\bigcap\mathcal F=\{2,3\}$이다.

빈 집합족의 합집합은 $\bigcup\varnothing=\varnothing$이다. 교집합은 기준 집합 $U$를 지정한 경우 $\bigcap\varnothing=U$로 정의한다. 기준 집합이 없다면 모든 집합을 원소로 갖는 집합이 존재하지 않으므로 일반적인 집합 교집합으로 정의하지 않는다.

### 합집합과 교집합의 분배법칙

임의의 $x\in U$에 대해 교집합은 합집합에 분배된다.

$$
\begin{aligned}
x\in A\cap\left(\bigcup_{i\in I}B_i\right)
&\Leftrightarrow (x\in A)\land\bigl[(\exists i\in I)(x\in B_i)\bigr]\\
&\Leftrightarrow (\exists i\in I)\bigl[(x\in A)\land(x\in B_i)\bigr]\\
&\Leftrightarrow x\in\bigcup_{i\in I}(A\cap B_i).
\end{aligned}
$$

가운데 동치는 $x\in A$의 참·거짓이 색인 $i$에 의존하지 않기 때문에 성립한다. $x\in A$이면 양쪽 모두 $x\in B_i$인 $i\in I$가 존재한다는 조건이고, $x\notin A$이면 양쪽 모두 거짓이다. 따라서 외연성 공리에 의해

$$A\cap\left(\bigcup_{i\in I}B_i\right)=\bigcup_{i\in I}(A\cap B_i).$$

합집합은 교집합에도 분배된다.

$$
\begin{aligned}
x\in A\cup\left(\bigcap_{i\in I}B_i\right)
&\Leftrightarrow (x\in A)\lor\bigl[(\forall i\in I)(x\in B_i)\bigr]\\
&\Leftrightarrow (\forall i\in I)\bigl[(x\in A)\lor(x\in B_i)\bigr]\\
&\Leftrightarrow x\in\bigcap_{i\in I}(A\cup B_i).
\end{aligned}
$$

가운데 동치에서 $x\in A$이면 양쪽 모두 참이다. 특히 오른쪽에서는 모든 $i\in I$에 대해 $x\in A$만으로 괄호 안의 논리합이 참이다. $x\notin A$이면 양쪽 모두 모든 $i\in I$에 대해 $x\in B_i$라는 조건이 된다. 따라서 외연성 공리에 의해

$$A\cup\left(\bigcap_{i\in I}B_i\right)=\bigcap_{i\in I}(A\cup B_i).$$


### 일반화된 드모르간 법칙

집합 $X$와 색인집합 $I$로 색인된 집합족 $(A_i)_{i\in I}$에 대해, $A_i\subseteq X$라 하자. 각 집합의 여집합은 기준 집합 $X$에 대한 차집합으로 정의한다.

$$
X\setminus A_i=\{x\in X\mid x\notin A_i\}.
$$

일반화된 드모르간 법칙은 다음과 같다.

$$
\begin{aligned}
X\setminus\left(\bigcup_{i\in I}A_i\right)
&=\bigcap_{i\in I}(X\setminus A_i),
X\setminus\left(\bigcap_{i\in I}A_i\right)
&=\bigcup_{i\in I}(X\setminus A_i).
\end{aligned}
$$

오른쪽 집합들은 모두 $X$의 부분집합이며, 빈 교집합도 기준 집합을 $X$로 하여 정의한다. 임의의 $x\in X$에 대해 소속 조건을 확인하면 첫 번째 등식은

$$
\begin{aligned}
x\in X\setminus\left(\bigcup_{i\in I}A_i\right)
&\Leftrightarrow x\notin\bigcup_{i\in I}A_i\\
&\Leftrightarrow \neg\bigl[(\exists i\in I)(x\in A_i)\bigr]\\
&\Leftrightarrow (\forall i\in I)(x\notin A_i)\\
&\Leftrightarrow (\forall i\in I)(x\in X\setminus A_i)\\
&\Leftrightarrow x\in\bigcap_{i\in I}(X\setminus A_i)
\end{aligned}
$$

이고, 두 번째 등식은

$$
\begin{aligned}
x\in X\setminus\left(\bigcap_{i\in I}A_i\right)
&\Leftrightarrow x\notin\bigcap_{i\in I}A_i\\
&\Leftrightarrow \neg\bigl[(\forall i\in I)(x\in A_i)\bigr]\\
&\Leftrightarrow (\exists i\in I)(x\notin A_i)\\
&\Leftrightarrow (\exists i\in I)(x\in X\setminus A_i)\\
&\Leftrightarrow x\in\bigcup_{i\in I}(X\setminus A_i)
\end{aligned}
$$

가 된다. 즉, $x$를 포함하는 $A_i$가 존재한다는 명제의 부정은 모든 $A_i$가 $x$를 포함하지 않는다는 것이고, 모든 $A_i$가 $x$를 포함한다는 명제의 부정은 $x$를 포함하지 않는 $A_i$가 적어도 하나 있다는 것이다. 각 동치가 모든 $x\in X$에 대해 성립하므로 외연성에 의해 두 등식이 성립한다.

$I=\varnothing$이면 빈 합집합은 $\varnothing$, $X$를 기준으로 한 빈 교집합은 $X$이다. 따라서 첫 번째 등식의 양변은 $X$, 두 번째 등식의 양변은 $\varnothing$이며, 두 법칙은 빈 색인집합에서도 성립한다.

## 4. 함수와 기수 (Functions and Cardinality)

### 함수와 사상

함수(function) 또는 사상(map, mapping) $f:A\to B$는 정의역(domain) $A$의 각 원소에 공역(codomain) $B$의 원소를 정확히 하나 대응시킨다. $f:A\to B$는 함수의 정의역과 공역을, $a\mapsto f(a)$는 원소의 대응을 나타낸다.

- 단사(injection): $f(a)=f(a')\Rightarrow a=a'$이다.
- 전사(surjection): $\forall b\in B,exists a\in A,\ (f(a)=b)$이다.
- 전단사(bijection): 단사이면서 전사인 함수이다.

### 기수 (Cardinality)

기수는 집합의 크기를 나타내며 $|A|$ 또는 $\text{card}(A)$로 표기한다. 두 집합의 기수가 같다는 것은 그 사이에 전단사가 존재한다는 뜻이다. 이는 집합 자체가 같다는 뜻이 아니다.

$$|A|=|B|\Leftrightarrow\exists\text{ 전단사 }f:A\to B.$$

$|A|\le|B|$는 단사 $A\to B$가 존재한다는 뜻이다. 유한집합의 기수는 원소의 개수이며 $|\varnothing|=0$이다. 자연수 집합의 기수는 $\aleph_0$이다. 칸토어–슈뢰더–베른슈타인 정리에 의해 양방향 단사가 존재하면 두 집합의 기수는 같다.

## 5. 곱집합 (Cartesian product, 데카르트 곱)

**정의**  
순서쌍은 한 원소는 첫 번째를 가리키고 다른 원소는 두 번째를 가리키는 서로다른 두 원소로 이루어진 집합이다.

두 집합 $A,B$의 곱집합은 다음과 같이 정의한다 (첫번째 항은 A에 속하고 두번째 항은 B에 속하는 모든 순서쌍의 집합).

$$A\times B=\{(a,b)\mid a\in A\land b\in B\}.$$

순서쌍(ordered pair)은 성분과 그 순서를 구별하는 대상이며, 다음 성질을 만족한다.

$$ (a,b)=(c,d)\Leftrightarrow(a=c\land b=d). $$

예를 들어 $A=\{1,2\}$, $B=\{a,b\}$이면 $A\times B=\{(1,a),(1,b),(2,a),(2,b)\}$이다.  
$\mathbb R^2=\mathbb R\times\mathbb R$는 실수 순서쌍으로 이루어진 카르테시안 평면을 나타낸다.

### 곱집합의 대수적 성질

- 흡수원소 성질(Absorbing element property): 공집합은 곱집합 연산의 흡수원소이다.

  $$A\times\varnothing=\varnothing\times A=\varnothing.$$

- 교환 동형(Commutativity up to isomorphism): $A\times B\cong B\times A$이다. 교환사상 $\sigma(a,b)=(b,a)$는 전단사이다. 두 곱집합은 일반적으로 동일한 집합이 아니다.
- 결합 동형(Associativity up to isomorphism): $(A\times B)\times C\cong A\times(B\times C)$이다. 결합사상 $((a,b),c)\mapsto(a,(b,c))$는 전단사이다. 중첩된 순서쌍의 구조가 다르므로 일반적으로 등호를 쓰지 않는다.
- 항등원에 대응하는 성질: 한 원소 집합 $\{*\}$에 대해 $A\times\{*\}\cong A\cong\{*\}\times A$이다.
- 단조성(Monotonicity): $A\subseteq A'$이고 $B\subseteq B'$이면 $A\times B\subseteq A'\times B'$이다.

여기서 $\cong$는 집합의 범주에서 동형, 즉 전단사가 존재함을 나타낸다. 위 교환·결합사상은 추가적인 선택 없이 정의되는 표준적인 전단사이다.

### 합집합 및 교집합과의 관계

$$
\begin{aligned}
A\times(B\cup C)&=(A\times B)\cup(A\times C),
A\times(B\cap C)&=(A\times B)\cap(A\times C),
A\times(B\setminus C)&=(A\times B)\setminus(A\times C).
\end{aligned}
$$

첫 번째 항등식은 논리곱의 논리합에 대한 분배법칙으로부터 성립한다. 두 번째 항등식은 논리곱의 멱등법칙, 교환법칙 및 결합법칙으로부터 성립한다.

**교집합에 대한 항등식의 증명.** 임의의 순서쌍 $(x,y)$에 대하여

$$
\begin{aligned}
(x,y)\in A\times(B\cap C)
&\Leftrightarrow x\in A\land(y\in B\land y\in C)\\
&\Leftrightarrow (x\in A\land x\in A)\land(y\in B\land y\in C)\\
&\Leftrightarrow (x\in A\land y\in B)\land(x\in A\land y\in C)\\
&\Leftrightarrow (x,y)\in A\times B\land(x,y)\in A\times C\\
&\Leftrightarrow (x,y)\in(A\times B)\cap(A\times C).
\end{aligned}
$$

두 번째 동치는 논리곱의 멱등법칙에, 세 번째 동치는 교환법칙과 결합법칙에 따른다. 따라서 양방향 포함관계가 성립하므로 외연성에 의해 두 집합은 같다.

보다 일반적으로 다음 항등식도 성립한다.

$$ (A\times B)\cap(C\times D)=(A\cap C)\times(B\cap D). $$

### 곱집합의 기수

기수의 곱셈(cardinal multiplication)은 곱집합의 기수로 정의한다.

$$|A|\cdot|B|:=|A\times B|.$$

이 정의는 유한집합뿐 아니라 무한집합에도 적용된다. 유한집합에서 $|A|=m$, $|B|=n$이면 $|A\times B|=mn$이다. 교환·결합 전단사에 의해 기수의 곱셈은 정확한 등호의 의미에서 교환법칙과 결합법칙을 만족한다.

### 곱집합 위의 사상 (Maps of Cartesian products)

> 참고  
>| 한글 | 영어 | 의미 |
>|---|---|---|
>| 관계 | Relation | 대상들 사이의 관계 |
>| 대응 | Correspondence | 한 대상과 다른 대상 사이의 연관 또는 대응관계 |
>| 함수 | Function | 각 입력에 정확히 하나의 출력을 대응시키는 >관계 |
>| 사상 | Map, Mapping | 함수와 동일하거나 특정 수학적 구조 사이의 함수를 의미하는 용어 |
>| 사영 | Projection | 특정 성분을 추출하거나 부분공간으로 보내는 사상 |
>| 변환 | Transformation | 대상의 상태, 위치 또는 표현을 변화시키는 사상 |
>| 연산 | Operation | 하나 이상의 원소로부터 새로운 원소를 산출하는 함수 |
>| 연산자 | Operator | 주로 벡터, 함수 등의 수학적 대상에 작용하는 사상 |
>| 사상 일반화 | Morphism | 범주론에서 대상 사이의 구조적 관계를 나타내는 화살표 |

**자연사영(Canonical projection, coordinate projection).** 곱집합에서 특정 성분을 추출하는 사영사상이다.

$$
\begin{aligned}
\pi_1:A\times B&\to A,\quad(a,b)\mapsto a,
\pi_2:A\times B&\to B,\quad(a,b)\mapsto b.
\end{aligned}
$$

$\pi_1$은 $B\ne\varnothing$ 또는 $A=\varnothing$일 때 그리고 그때만 전사이다. $\pi_2$에 대해서는 $A,B$의 역할을 바꾸면 된다. $A,B$가 모두 비공집합이면 $\pi_1$이 단사일 필요충분조건은 $|B|=1$이다.

부분집합 $R\subseteq A\times B$의 사영은 사영사상에 의한 상(image)이다.

$$
\begin{aligned}
\pi_1(R)&=\{a\in A\mid\exists b\in B,\ ((a,b)\in R)\},
\pi_2(R)&=\{b\in B\mid\exists a\in A,\ ((a,b)\in R)\}.
\end{aligned}
$$

이 개념은 이항관계(binary relation)의 정의역과 치역, 확률론의 주변분포 등을 다루는 데 활용된다.

**곱사상(Product map).** $f:A\to C$, $g:B\to D$에 대해

$$f\times g:A\times B\to C\times D,\qquad (a,b)\mapsto(f(a),g(b)).$$

**대각사상(Diagonal map).** $\Delta_A:A\to A\times A$를 $a\mapsto(a,a)$로 정의한다.

### 곱집합의 보편성 (Universal property)

임의의 집합 $X$와 사상 $f:X\to A$, $g:X\to B$가 주어지면 다음 조건을 만족하는 유일한 사상 $h:X\to A\times B$가 존재한다.

$$\pi_1\circ h=f,\qquad\pi_2\circ h=g.$$

구체적으로 $h(x)=(f(x),g(x))$이며, 두 성분이 지정되면 순서쌍이 유일하게 결정되므로 $h$도 유일하다. 이 성질은 곱집합과 자연사영을 함께 특징짓는 성질이며, 범주론에서는 이를 곱(product)의 정의로 일반화한다.

## 6. 첨수곱 (Indexed Cartesian product)

첨수집합 $I$와 첨수족 $(A_i)_{i\in I}$가 주어졌을 때 첨수곱은 다음과 같다.

$$\prod_{i\in I}A_i=\left\{f:I\to\bigcup_{i\in I}A_i\;\middle|\;\forall i\in I,\ (f(i)\in A_i)\right\}.$$

즉, 각 첨수 $i$에서 대응하는 집합 $A_i$의 원소를 하나씩 지정하는 함수들의 집합이다. 곱의 각 원소는 $(a_i)_{i\in I}$로도 표기하며 $a_i=f(i)$이다.

- 유한곱: $I=\{1,\ldots,n\}$이면 $\prod_{i=1}^n A_i$는 $n$-튜플의 집합과 자연적으로 전단사이다.
- 무한곱: $\prod_{n\in\mathbb N}\{0,1\}$은 무한 이진수열의 집합이다. 따라서 그 기수는 $2^{\aleph_0}$이다.
- 빈곱(empty product): $I=\varnothing$이면 유일한 빈 함수가 존재하므로 $\prod_{i\in\varnothing}A_i=\{\varnothing\}$이며 기수는 $1$이다. 여기서는 함수를 순서쌍들의 집합으로 표현한다.
- 좌표사영: 각 $j\in I$에 대해 $\pi_j:\prod_{i\in I}A_i\to A_j$를 $\pi_j(f)=f(j)$로 정의한다.
- 단조성: 같은 첨수집합 위에서 $\forall i\in I,\ (B_i\subseteq A_i)$이면 $\prod_{i\in I}B_i\subseteq\prod_{i\in I}A_i$이다.

### 선택공리와 첨수곱

어느 한 성분집합이 공집합이면 첨수곱도 공집합이다. 반대로 모든 성분집합이 비공집합이라는 사실만으로 임의의 첨수곱이 비공집합임을 보장하는 명제는 ZF 집합론에서 선택공리(Axiom of Choice, AC)와 동치이다.

$$\left(\forall i\in I,\ A_i\ne\varnothing\right)\Rightarrow\prod_{i\in I}A_i\ne\varnothing.$$

단, 유한곱이나 명시적인 선택함수를 구성할 수 있는 경우에는 선택공리를 별도로 사용할 필요가 없다.

### 첨수곱과 집합족의 관계

첨수곱은 유한한 곱집합을 임의의 첨수집합으로 일반화한 것이다. 첨수는 반드시 자연수일 필요는 없다. 첨수가 없는 집합족 $\mathcal F$에 대해서는 $I=\mathcal F$, $A_i=i$로 두어 집합 자체를 첨수로 사용할 수 있다.

$$\prod_{A\in\mathcal F}A=\{f:\mathcal F\to\bigcup\mathcal F\mid\forall A\in\mathcal F,\ (f(A)\in A)\}.$$

다만 첨수족에서는 같은 집합이 여러 첨수에 등장할 수 있으므로 단순히 집합족으로 바꾸면 곱의 성분 정보가 소실될 수 있다. 예를 들어 $(A_1,A_2)=(\{0,1\},\{0,1\})$의 곱은 원소가 네 개이지만, 상으로 얻은 집합족 $\mathcal F=\{\{0,1\}\}$의 곱은 원소가 두 개이다.

## 참고문헌

- Theodore Sundstrom, *Mathematical Reasoning: Writing and Proof*, [2.2 Logically Equivalent Statements](https://math.libretexts.org/Bookshelves/Mathematical_Logic_and_Proof/Book%3A_Mathematical_Reasoning__Writing_and_Proof_%28Sundstrom%29/02%3A_Logical_Reasoning/2.02%3A_Logically_Equivalent_Statements), [5.3 Properties of Set Operations](https://math.libretexts.org/Bookshelves/Mathematical_Logic_and_Proof/Book%3A_Mathematical_Reasoning__Writing_and_Proof_%28Sundstrom%29/05%3A_Set_Theory/5.03%3A_Properties_of_Set_Operations).
- Alan Doerr and Kenneth Levasseur, *Applied Discrete Structures*, [3.4 The Laws of Logic](https://math.libretexts.org/Bookshelves/Combinatorics_and_Discrete_Mathematics/Applied_Discrete_Structures_%28Doerr_and_Levasseur%29/03%3A_Logic/3.04%3A_The_Laws_of_Logic).
- Dana C. Ernst, *An Introduction to Proof via Inquiry-Based Learning*, [3.4 Indexing Sets](https://math.libretexts.org/Bookshelves/Mathematical_Logic_and_Proof/An_Introduction_to_Proof_via_Inquiry-Based_Learning_%28Ernst%29/03%253A_New_Page/3.04%253A_New_Page).
- The CRing Project, [§0.3 Various universal constructions](https://math.uchicago.edu/~amathew/CRing.pdf#page=29).
