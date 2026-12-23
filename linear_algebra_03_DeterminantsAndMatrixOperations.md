# 선형대수학 03 — 행렬식과 구조적 행렬 연산

01장에서 벡터공간과 행렬의 기본 연산을 정의하고, 02장에서 선형사상과 행렬표현, 계수, 가역성 및 소거법의 관계를 확립하였다. 이 장에서는 정사각행렬에 스칼라 하나를 대응시키는 행렬식을 엄밀하게 정의하고, 그 성질을 이용하여 가역성·소행렬식·블록 소거·저계수 갱신을 연구한다. 또한 대각합, 직합, Hadamard 곱과 Kronecker 곱의 구조를 다룬다.

* 참고: https://namu.wiki/w/%ED%96%89%EB%A0%AC%EC%8B%9D#s-8.3
  - 행렬식 관련 역사(?)
  - 실베스터와 케일리는 연립방정식의 식과 미지수의 수에 따라 고유한 식에 따라 연립방정식의 해가 다르게 나오는 것을 발견하면서, 이 값이 해의 존재 여부(궁극적으로는 행렬의 가역 여부)를 '판별'한다는 뜻에서 "determinant"라는 용어가 영어에서도 사용되었다. 
  - 여기서 해밀턴이 연립방정식의 미지수와 그 계수를 서로 분리하여 나타낼 수 있음을 생각해냈고, 그 계수만을 모아 괄호로 묶어서 나타낸 직사각형 형태의 '현대적인 모습의 행렬' 사이에서 따로 덧셈과 곱셈이 가능함을 선보였다.

## 공통 표기와 범위

- $F$는 기본적으로 $\mathbb R$ 또는 $\mathbb C$이다. 내적에 의존하지 않는 행렬식과 행렬곱 정리는 임의의 체에서도 성립한다. 행렬의 성분은 가환성을 갖는다고 가정한다.
- $A^T$는 전치, $A^*=\overline A^T$는 켤레전치, $\text{adj}A$는 여인수로 구성한 고전적 수반행렬(adjugate)이다. 
- $[n]=\{1,\ldots,n\}$, $S_n$은 $[n]$의 순열 전체, $I_n$은 단위행렬이다. $I,J$가 행·열 인덱스 집합일 때 $A[I,J]$는 각각 오름차순으로 선택한 소행렬이다.
- $r(A)=\text{rank}A$이며 계수에 관한 증명은 02장의 결과를 사용한다. 행렬식은 정사각행렬에만 정의한다. $0\times0$ 행렬의 행렬식은 1로 규약한다.
- 04장에서 내적·정사영, 05장에서 고윳값·스펙트럼, 06장에서 양정치성·행렬분해, 07장에서 행렬미분, 08장에서 통계 응용을 상세히 다룬다. 이 장은 그 과정에서 사용될 대수적 항등식의 증명을 담당한다.

## 1. 행렬식의 개념과 순열 전개

### 1.1. 무엇을 측정하는가?

00장에서 평면벡터 $u=(a,c)^T,v=(b,d)^T$로 만든 평행사변형의 면적이 $|ad-bc|$임을 확인하였다. 이때 부호 있는 스칼라 $ad-bc$는 면적뿐 아니라 방향을 나타낸다.

$$A=[u\ v]=\begin{pmatrix}a&b\\c&d\end{pmatrix},\qquad\det A=ad-bc.$$

이는 2차원 선형사상의 부호 있는 면적 배율이다. $\det A=0$이면 두 열이 한 직선 위에 놓여 평행사변형의 면적이 0이다. 행렬식은 이 개념을 일반 정사각행렬로 확장한다. 단, 행렬식은 스칼라 하나이므로 행렬의 모든 정보를 보존하는 것은 아니다. 예를 들어 $I_2$와 $\text{diag}(2,1/2)$는 행렬식이 1이지만 다른 선형사상이다.

일반 복소수 행렬의 행렬식은 복소수일 수 있다. 따라서 실수의 부호와 방향이라는 설명은 실수 선형공간에 적용하는 기하학적 해석이며, 복소수에서는 동일한 대수적 정의를 사용한다.

현대 행렬식의 엄밀한 정의는 Leibniz 공식으로, 행렬에서 각 행과 각 열마다 정확히 하나의 원소를 선택하는 모든 경우를 고려하고, 선택된 원소들의 곱에 순열의 부호를 부여하여 합산한 것이다. 이에 순열 개념을 먼저 살펴보자. 

### 1.2. 순열 (permutation)과 부호

**정의 1.1.** 순열은 $[n]\to[n]$인 전단사 $\sigma$다. 이를 $(\sigma(1),\ldots,\sigma(n))$으로 표기한다. 가능한 순열의 개수는 $n!$이다. 순열에서 위치 $i<j$임에도 $\sigma(i)>\sigma(j)$인 쌍을 역전(inversion)이라 한다. $\#$은 원소갯수를 의미한다.

$$\text{inv}(\sigma)=\#\{(i,j):1\le i<j\le n,\ \sigma(i)>\sigma(j)\}.$$

**정의 1.2.** 순열의 부호(sign)는

$$\text{sgn}(\sigma)=(-1)^{\text{inv}(\sigma)}$$

이며 역전 수가 짝수이면 +1, 홀수이면 -1이다.

**예제 1.1.** $\sigma=(3,1,2)$이면 역전은 $(1,2),(1,3)$ 두 개다. 따라서 $\text{sgn}\sigma=1$이다. $\tau=(3,2,1)$은 역전이 세 개이므로 부호가 -1이다.

**정리 1.1.** 두 위치를 교환하는 순열을 전치(transposition)라 하자. 한 번의 전치는 순열의 부호를 반전시킨다. 또한

$$\text{sgn}(\sigma\circ\tau)=\text{sgn}\sigma\text{sgn}\tau,\qquad\text{sgn}(\sigma^{-1})=\text{sgn}\sigma.$$

**증명.** 
**합성의 부호**. 합성은 $(\rho\circ t)(i)=\rho(t(i))$로 쓴다. 따라서 순열 $\rho$의 목록에서 두 위치를 바꾸는 것은 그 위치를 교환하는 전치 $t$를 오른쪽에 합성하는 것이다.

이제 $k=\text{inv}(\tau)$라 하자. 순열에 인접한 역전쌍이 없으면 목록 전체가 증가하므로 항등순열 ($\mathrm{id}=(1,2,\ldots,n)$) 이다. 따라서 현재 순열이 항등순열이 아닌 동안 인접한 역전쌍을 하나씩 교환할 수 있다. 각 교환에서 역전 수가 정확히 $1$씩 줄어드므로, 적용한 전치를 순서대로 $t_1,\ldots,t_k$라 하면

$$\tau\circ t_1\circ\cdots\circ t_k=\mathrm{id}.$$

각 전치는 자기 자신의 역이므로 양변을 정리하면

$$
\tau=(t_1\circ\cdots\circ t_k)^{-1}
=t_k\circ\cdots\circ t_1.
$$

이 등식을 $\sigma\circ\tau$에 대입한다.

$$\sigma\circ\tau=\sigma\circ t_k\circ\cdots\circ t_1.$$

오른쪽 식은 $\sigma$에서 시작하여 $t_k,t_{k-1},\ldots,t_1$을 차례로 오른쪽에 합성한 결과다. 매번 부호가 뒤집히므로

$$
\text{sgn}(\sigma\circ\tau)
=(-1)^k\text{sgn}(\sigma)
=\text{sgn}(\tau)\text{sgn}(\sigma).
$$

마지막 등식은 $k=\text{inv}(\tau)$라는 정의에서 따른다.

**역순열의 부호**. 방금 증명한 합성 공식을 적용하면

$$
1=\text{sgn}(\mathrm{id})
=\text{sgn}(\sigma\circ\sigma^{-1})
=\text{sgn}(\sigma)\text{sgn}(\sigma^{-1}).
$$

$\text{sgn}(\sigma)\in\{-1,1\}$이므로 $\text{sgn}(\sigma^{-1})=\text{sgn}(\sigma)$이다. $\square$

### 1.3. Leibniz 공식 (라이프니츠 공식)

**정의 1.3 (행렬식, determinant).** $A=(a_{ij})\in F^{n\times n}$에 대해

$$\boxed{\det A=\sum_{\sigma\in S_n}\text{sgn}(\sigma)\prod_{i=1}^n a_{i,\sigma(i)}.}$$

각 항은 모든 행에서 하나씩, 모든 열에서도 하나씩 성분을 선택하여 곱한 것이다. 순열의 부호에 따라 더하거나 뺀다. 같은 열을 두 번 선택한 항은 나타나지 않는다.

**1차 행렬식**
$1\times1$ 행렬 $A=(a)$의 행렬식은 **유일한 성분 $a$** 이다.

$$
\det A=\det\begin{pmatrix}a\end{pmatrix}=a.
$$

이는 행렬식의 일반 정의인 **Leibniz 공식**에서 바로 나온다. $n=1$이면 집합 $\{1\}$의 순열은 항등순열 $\mathrm{id}$ 하나뿐이고, 그 부호는 $+1$이다. 따라서

$$
\det A
=\sum_{\sigma\in S_1}\text{sgn}(\sigma)\,a_{1,\sigma(1)}
=(+1)a_{11}
=a.
$$

여인수 전개로 계산해도 같다. 유일한 행과 열을 지우면 $0\times0$ 행렬이 남고, 그 행렬식은 $1$로 정하므로 $\det A=(-1)^{1+1}a\cdot1=a$이다.

**2차 행렬식.** $S_2$에는 $(1,2)$와 $(2,1)$ 두 순열이 있고 부호는 각각 +1, -1이다. 그러므로

$$\det\begin{pmatrix}a&b\\c&d\end{pmatrix}=ad-bc.$$

**3차 행렬식.** 여섯 순열은 다음과 같다.

| 순열 | 역전 수 | 부호 | 곱 항 |
|---|---:|:---:|---|
| $(1,2,3)$ | 0 | + | $a_{11}a_{22}a_{33}$ |
| $(1,3,2)$ | 1 | - | $a_{11}a_{23}a_{32}$ |
| $(2,1,3)$ | 1 | - | $a_{12}a_{21}a_{33}$ |
| $(2,3,1)$ | 2 | + | $a_{12}a_{23}a_{31}$ |
| $(3,1,2)$ | 2 | + | $a_{13}a_{21}a_{32}$ |
| $(3,2,1)$ | 3 | - | $a_{13}a_{22}a_{31}$ |

따라서

$$\begin{aligned}
\det A={}&a_{11}a_{22}a_{33}+a_{12}a_{23}a_{31}+a_{13}a_{21}a_{32}\\
&-a_{11}a_{23}a_{32}-a_{12}a_{21}a_{33}-a_{13}a_{22}a_{31}.
\end{aligned}$$

이 식은 3차 행렬에서 대각선 방향으로 계산하는 Sarrus 법칙과 같다. 4차 이상에서 동일한 대각선 그림을 반복하는 것은 일반적인 행렬식 계산법이 아니다. $n$차에서는 $n!$개의 항이 생기므로 직접 순열 전개는 계산량이 빠르게 증가한다.

**예제 1.2.**

$$A=\begin{pmatrix}1&2&3\\0&4&5\\1&0&6\end{pmatrix}$$

이면

$$\det A=1\cdot4\cdot6+2\cdot5\cdot1+3\cdot0\cdot0-1\cdot5\cdot0-2\cdot0\cdot6-3\cdot4\cdot1=22.$$

## 2. 교대 다중선형성과 행렬식의 기본정리

### 2.1. 다중선형과 교대성

벡터를 입력으로 하는 함수 $D:(F^n)^n\to F$가 다른 모든 인수를 고정할 때 각 인수에 대해 선형이면 다중선형(multilinear)이라고 한다. 예를 들어 $j$번째 인수에서

$$D(v_1,\ldots,au+bw,\ldots,v_n)=aD(v_1,\ldots,u,\ldots,v_n)+bD(v_1,\ldots,w,\ldots,v_n)$$

가 성립해야 한다. 모든 인수를 한꺼번에 선형결합하는 공동선형성과는 다르다. 동일한 두 인수가 있으면 함수값이 0인 경우 교대(alternating)라고 한다.

**정리 2.1.** Leibniz 공식으로 정의한 행렬식 $D(v_1,\ldots,v_n)=\det[v_1\ \cdots\ v_n]$은 다음을 만족한다.

1. 각 열에 대해 다중선형이다.
2. 두 열이 같으면 행렬식은 0이다.
3. $D(e_1,\ldots,e_n)=\det I_n=1$이다.

**증명.** Leibniz 공식의 각 곱에는 $j$열의 성분이 정확히 하나씩 나타난다. 그 열을 $au+bw$로 바꾸면 해당 곱의 그 성분에서 분배법칙을 적용할 수 있다. 모든 순열 항을 더하면 $a\det[\cdots,u,\cdots]+b\det[\cdots,w,\cdots]$가 된다.

두 열 $j,k$가 같다면 열 인덱스 $j,k$를 맞바꾸는 전치 $\tau$에 의해 순열 $\sigma$와 $\tau\circ\sigma$를 쌍으로 묶을 수 있다. 두 순열은 서로 다르며 부호는 반대다. 같은 열의 성분을 선택하므로 두 곱의 값은 같다. 따라서 각 쌍의 합이 0이고 전체 행렬식도 0이다.

$I_n$에서는 항등순열에 해당하는 항만 1이고 나머지 항은 0이다. 따라서 $\det I_n=1$이다. $\square$

**따름정리 2.1 (두 열 교환).** 두 열을 바꾸면 행렬식의 부호가 반전된다.

**증명.** 다른 열을 고정하고 두 위치를 $x,y$로 표시하자. 교대성과 다중선형성으로

$$0=D(\ldots,x+y,\ldots,x+y,\ldots)=D(\ldots,x,\ldots,y,\ldots)+D(\ldots,y,\ldots,x,\ldots).$$

두 동일 인수를 가진 항은 0이므로 원하는 부호 반전이 얻어진다. $\square$

이 증명은 특성 2인 체에서도 성립한다. 그러한 체에서는 $-1=1$이므로 단순히 교환 시 부호가 바뀐다는 조건만으로 교대성을 정의하지 않고, 두 인수가 같으면 0이라는 조건을 직접 사용한다.

### 2.2. 행렬식의 존재성과 유일성

**정리 2.2.** $F^n$의 $n$개 벡터에 대한 교대 다중선형 함수 중 $D(e_1,\ldots,e_n)=1$인 함수는 유일하며, 정리 2.1의 행렬식이 그 함수다.

**증명.** 존재성은 정리 2.1에서 확보하였다. 유일성을 보이기 위해 조건을 만족하는 임의의 $D$를 생각한다. 각 열벡터 $v_j=\sum_i a_{ij}e_i$를 대입하고 다중선형성을 $n$번 적용하면

$$D(v_1,\ldots,v_n)=\sum_{i_1=1}^n\cdots\sum_{i_n=1}^n\left(\prod_{j=1}^n a_{i_jj}\right)D(e_{i_1},\ldots,e_{i_n}).$$

어떤 $i_j$가 중복되면 교대성에 의해 해당 항은 0이다. 남은 항에서는 $(i_1,\ldots,i_n)$이 $[n]$의 순열 $\sigma$다. 두 인수를 교환할 때마다 부호가 바뀌므로

$$D(e_{\sigma(1)},\ldots,e_{\sigma(n)})=\text{sgn}\sigma\,D(e_1,\ldots,e_n)=\text{sgn}\sigma.$$

따라서

$$D(v_1,\ldots,v_n)=\sum_{\sigma\in S_n}\text{sgn}\sigma\prod_{j=1}^n a_{\sigma(j),j}.$$

$\tau=\sigma^{-1}$로 치환하면 $a_{\sigma(j),j}=a_{i,\tau(i)}$ ($i=\sigma(j)$)이고 순열 부호는 동일하다. 따라서 Leibniz 공식과 일치한다. 다른 함수도 반드시 같은 값을 갖는다. $\square$

정규화 조건 $D(e_1,\ldots,e_n)=1$을 요구하지 않고 교대 다중선형성만 요구하면 $D=c\det$ 꼴이며 $c=D(e_1,\ldots,e_n)$이다. 증명에서 마지막 기저값을 $c$로 유지하면 된다. 이 성질이 행렬식 곱셈법칙의 핵심이다.

### 2.3. 전치·곱셈·스칼라배 법칙

**정리 2.3.** $A\in F^{n\times n}$이면 $\det A^T=\det A$이다.

**증명.**

$$\begin{aligned}\det A^T&=\sum_{\sigma\in S_n}\text{sgn}(\sigma)\prod_i a_{\sigma(i),i}\\&=\sum_{\tau\in S_n}\text{sgn}(\tau)\prod_j a_{j,\tau(j)}=\det A,\end{aligned}$$

여기서 $\tau=\sigma^{-1}$로 치환하였다. $\square$

따라서 행렬식은 각 행에 대해서도 다중선형이고 교대성을 만족한다. 행과 열에 대한 동일한 성질을 모두 사용할 수 있다.

**정리 2.4 (곱의 행렬식).** 같은 크기의 정사각행렬에 대해

$$\boxed{\det(AB)=\det A\det B.}$$

**증명.** $A$를 고정하고 $B=[b_1\ \cdots\ b_n]$의 열들에 대한 함수

$$D_A(b_1,\ldots,b_n)=\det[Ab_1\ \cdots\ Ab_n]$$

를 정의한다. $b_j\mapsto Ab_j$가 선형이고 행렬식이 각 열에 선형이므로 $D_A$도 다중선형이다. 두 $b_j,b_k$가 같으면 두 상 $Ab_j,Ab_k$도 같으므로 교대적이다. 각 입력에 표준기저를 취하면 $D_A(e_1,\ldots,e_n)=\det A$이다. 정리 2.2의 정규화를 생략한 형태를 적용하면 $D_A(B)=(\det A)\det B$이다. 왼쪽은 $\det(AB)$이므로 결론을 얻는다. $\square$

가역성을 가정하지 않았으므로 특이행렬에도 성립한다. 이 정리는 곱의 결과가 교환 가능하다는 뜻은 아니다. 일반적으로 $AB\ne BA$이지만 $\det(AB)=\det(BA)$이다.

**따름정리 2.2.**

$$\det(cA)=c^n\det A,\qquad\det(A^k)=(\det A)^k\quad(k\ge1).$$

첫 등식은 $n$개의 열에서 각각 $c$를 인수로 꺼낸 것이고, 둘째는 곱셈법칙의 반복 적용이다. $A^0=I$이므로 $k=0$은 별도로 $\det I=1$로 처리한다. 음의 정수 $k$에서는 $A$가 가역이어야 한다.

**반례 2.1.** 행렬식은 행렬 전체에 대한 선형사상이 아니다. $A=B=I_2$일 때

$$\det(A+B)=\det(2I_2)=4\ne2=\det A+\det B.$$

각 열을 독립적으로 하나씩 변화시킬 때의 선형성과 행렬 전체의 가법성을 구별해야 한다. $n=1$에서는 행렬식이 성분 자체이므로 선형이다.

정확히는 $A=[a_1\ \cdots\ a_n]$, $B=[b_1\ \cdots\ b_n]$에 대해 $\det(A+B)$의 다중선형 전개에는 $2^n$개의 항이 있다. $S\subseteq[n]$에 대해 $c_j^{(S)}=b_j$ ($j\in S$), $c_j^{(S)}=a_j$ ($j\notin S$)라 놓으면

$$\det(A+B)=\sum_{S\subseteq[n]}\det[c_1^{(S)}\ \cdots\ c_n^{(S)}].$$

이 가운데 $S=\varnothing$인 항은 $\det A$, $S=[n]$인 항은 $\det B$이고, 나머지는 혼합된 열의 행렬식이다. 따라서 일반적으로 혼합항이 남는다. 임의의 체에서도 $A=\text{diag}(1,0)$, $B=\text{diag}(0,1)$이면 $\det(A+B)=1$이지만 $\det A+\det B=0$으로 가법성이 실패한다.

### 2.4. 기본 행연산과 삼각행렬의 행렬식

02장의 기본행연산에 교대 다중선형성을 적용하면 다음 규칙을 얻는다.

| 행연산 | 행렬식의 변화 | 이유 |
|---|---|---|
| 두 행 교환 | -1배 | 교대성에 따른 부호 반전 |
| 한 행을 $c\ne0$배 | $c$배 | 해당 행의 선형성 |
| 다른 행의 $c$배 더하기 | 변하지 않음 | 전개 시 중복 행을 가진 추가 항이 0 |

예를 들어 $R_i\leftarrow R_i+cR_j$이면

$$\det A'=\det A+c\det[\ldots,R_j,\ldots,R_j,\ldots]=\det A.$$

각 규칙은 열연산에도 성립한다.

**정리 2.5.** 상삼각 또는 하삼각 행렬 $U$에 대해 $\det U=\prod_i u_{ii}$이다.

**증명.** 상삼각행렬에서는 $i>j$이면 $u_{ij}=0$이다. 순열 항이 비영이려면 모든 $i$에서 $\sigma(i)\ge i$여야 한다. 그런데 $\sum_i\sigma(i)=\sum_i i$이므로 어느 하나라도 엄격한 부등식이라면 합이 달라진다. 따라서 모든 $i$에서 $\sigma(i)=i$인 항등순열만 비영일 가능성이 있다. 이 항은 대각곱이다. 하삼각은 전치하여 적용한다. $\square$

**예제 2.1 (소거에 의한 행렬식).**

$$A=\begin{pmatrix}2&1&3\\4&3&7\\-2&2&-1\end{pmatrix}\xrightarrow{R_2-2R_1,\ R_3+R_1}\begin{pmatrix}2&1&3\\0&1&1\\0&3&2\end{pmatrix}\xrightarrow{R_3-3R_2}\begin{pmatrix}2&1&3\\0&1&1\\0&0&-1\end{pmatrix}.$$

행 덧셈만 사용하였으므로 행렬식은 보존되며 $\det A=2\cdot1\cdot(-1)=-2$이다.

일반적으로 행 교환을 $s$번 사용하고 행을 임의로 스케일링하지 않은 소거로 상삼각행렬 $U$를 얻으면

$$\det A=(-1)^s\prod_i u_{ii}.$$

행 스칼라배도 사용했다면 그 배율의 곱을 나누어야 한다. 실제 행렬식 계산에서는 $n!$개 항을 직접 전개하기보다 가우스 소거 또는 06장의 LU 분해를 이용하는 것이 일반적이다. 부동소수점에서는 피벗 선택과 대각곱의 오버플로·언더플로에 유의하며, 큰 행렬의 경우 부호와 로그 절댓값을 분리하여 계산하기도 한다.

### 2.5. 가역성과 행렬식, 기저 불변성

**정리 2.6.** $A\in F^{n\times n}$에 대해 다음 조건들은 동치다.

$$\det A\ne0\iff A\text{ 가역}\iff r(A)=n\iff\ker A=\{0\}.$$

**증명.** 가역이면 $AA^{-1}=I$이므로 $\det A\det A^{-1}=1$이다. 따라서 $\det A\ne0$이다. 반대로 가역이 아니면 02장의 가역성 정리에 의해 열벡터들이 선형종속이다. 따라서 어느 한 열 $v_j$가 다른 열들의 선형결합으로 표현된다. 그 열에서 다중선형성을 적용하면 모든 항에 같은 두 열이 등장하므로 0이다. 따라서 $\det A=0$이다. 나머지 조건은 02장의 차원정리 및 가역성 동치조건에서 성립한다. $\square$

그러므로 가역행렬은 모든 방향의 정보를 보존하고, 특이행렬은 적어도 하나의 비영 방향을 소실시킨다. 행렬식은 이 구별을 스칼라 하나로 표현한다. 정사각행렬에서 행·열 독립성, RREF가 $I_n$인 조건, 모든 $b$에 대한 $Ax=b$의 유일해 조건도 위와 동치다.

**정리 2.7 (닮음 불변성).** 가역 $P$에 대해

$$\det(P^{-1}AP)=\det P^{-1}\det A\det P=\det A.$$

따라서 자기사상 $T:V\to V$의 행렬식을 $\det[T]_{B\leftarrow B}$로 정의하면 기저 $B$의 선택에 의존하지 않는다. 반면 $T:V\to W$의 양쪽 기저를 독립적으로 변경하면 $A'=Q^{-1}AP$에 대해

$$\det A'=\frac{\det P}{\det Q}\det A$$

이다($\dim V=\dim W$인 경우). 이때 행렬식은 일반적으로 변한다. 02장의 행렬 동치와 닮음의 차이에서 나오는 결과다.

### 2.6. 실수 행렬식의 부피 해석

실수 $n\times n$ 행렬 $A=[a_1\ \cdots\ a_n]$가 단위 정육면체 $[0,1]^n$에 작용하면

$$P_A=\left\{\sum_{j=1}^n t_ja_j:0\le t_j\le1\right\}$$

라는 평행육면체(일반 차원에서는 parallelotope)를 만든다. 그 $n$차원 부피는 $|\det A|$이다. 실수에서 원점을 지나는 가역 기본행변환은 좌표 교환, 한 좌표 방향의 스케일링, 다른 좌표에 비례하는 전단(shear)으로 해석된다. 좌표 교환은 부피를 보존하고 방향을 반전시키며, 스케일링은 부피를 $|c|$배, 전단은 높이와 단면적을 유지하여 부피를 보존한다. 가역행렬을 기본행렬들의 곱으로 나타내면 이 배율의 곱은 곱셈법칙에 의해 $|\det A|$이다. 특이행렬에서는 모든 상이 차원 $n$ 미만의 부분공간에 속해 $n$차원 부피가 0이다.

**예제 2.2.** $A=\begin{pmatrix}2&1\\0&3\end{pmatrix}$는 단위 정사각형을 밑변 2, 높이 3인 평행사변형으로 보내므로 면적은 6이다. $\det A=6$이다. 두 열을 교환한 행렬의 행렬식은 -6이지만 실제 면적은 여전히 6이다. 부호는 면적의 부호가 아니라 방향을 나타낸다.

## 3. 소행렬식과 라플라스 전개

### 3.1. 소행렬·소행렬식·여인수의 구별

**정의 3.1.** $A\in F^{m\times n}$에서 행 인덱스 집합 $I$, 열 인덱스 집합 $J$를 선택해 얻는 행렬을 $A[I,J]$라 한다. 이는 소행렬(submatrix)이다. $|I|=|J|=k$이면 $k\times k$ 소행렬의 행렬식 $\det A[I,J]$를 $k$차 소행렬식(minor)이라 한다. $m,n$ 자체가 같을 필요는 없다.

정사각 $A$에 대해 다음 기호를 구별한다.

| 기호 | 명칭 | 의미 |
|---|---|---|
| $A_{\widehat i,\widehat j}$ | 삭제 소행렬 | $i$행과 $j$열을 삭제한 $(n-1)\times(n-1)$ 행렬 |
| $m_{ij}=\det A_{\widehat i,\widehat j}$ | 소행렬식(minor) | 위 소행렬의 행렬식인 스칼라 |
| $c_{ij}=(-1)^{i+j}m_{ij}$ | 여인수(cofactor) | 부호를 곱한 소행렬식인 스칼라 |

**예제 3.1.** $A=\begin{pmatrix}1&2&3\\4&5&6\\7&8&10\end{pmatrix}$에서 $i=1,j=2$이면

$$A_{\widehat1,\widehat2}=\begin{pmatrix}4&6\\7&10\end{pmatrix},\qquad m_{12}=40-42=-2,\qquad c_{12}=(-1)^3(-2)=2.$$

행렬 자체와 행렬식인 수를 혼용하면 안 된다. 특히 $a_{ij}c_{ij}$는 두 스칼라의 곱이다.

### 3.2. 라플라스 전개

**정리 3.1 (Laplace expansion).** 임의의 고정 행 $i$ 또는 열 $j$에 대해

$$\boxed{\det A=\sum_{j=1}^n a_{ij}c_{ij}\quad(\text{행 전개}),\qquad \det A=\sum_{i=1}^n a_{ij}c_{ij}\quad(\text{열 전개}).}$$

**증명.** Leibniz 전개의 순열을 $\sigma(i)=j$라는 조건에 따라 분할한다. 각 묶음의 곱에는 $a_{ij}$가 공통으로 포함된다. 해당 행과 열을 각각 첫 위치로 옮기면 인접 교환이 $(i-1)+(j-1)$번 필요하다. 따라서 묶음의 부호는 $(-1)^{i+j-2}=(-1)^{i+j}$와 나머지 순열의 부호의 곱이다. 남은 행·열은 원래의 상대적 순서대로 정렬되어 있으므로 나머지 항의 합은 $\det A_{\widehat i,\widehat j}$이다. 따라서 이 묶음의 합이 $a_{ij}(-1)^{i+j}m_{ij}$이다. 모든 $j$에 대해 합하면 행 전개를 얻는다. 열 전개는 전치 불변성을 적용하면 된다. $\square$

여인수의 부호는 다음과 같이 교대로 나타난다.

$$\begin{pmatrix}+&-&+&\cdots\\-&+&-&\cdots\\+&-&+&\cdots\\\vdots&\vdots&\vdots&\ddots\end{pmatrix}.$$

**예제 3.2.** $A=\begin{pmatrix}1&2&3\\0&4&5\\1&0&6\end{pmatrix}$의 첫 번째 열로 전개하면 0인 항이 하나 있으므로

$$\det A=1\begin{vmatrix}4&5\\0&6\end{vmatrix}+0+1\begin{vmatrix}2&3\\4&5\end{vmatrix}=24+(10-12)=22.$$

첫 번째 행으로 전개하면 $24-2(-5)+3(-4)=22$이다. 전개 기준은 계산이 쉬운 행이나 열을 선택하면 된다. $n=1$에서 유일한 여인수는 빈 행렬의 행렬식 1이므로 전개 공식이 그대로 성립한다.

### 3.3. 일반화 라플라스 전개

**정리 3.2.** $I\subseteq[n]$, $|I|=k$이면

$$\boxed{\det A=\sum_{\substack{J\subseteq[n]\\|J|=k}}(-1)^{\sum_{i\in I}i+\sum_{j\in J}j}\det A[I,J]\det A[I^c,J^c].}$$

**증명.** 순열들을 $\sigma(I)=J$에 따라 나눈다. $I=\{i_1<\cdots<i_k\}$를 앞쪽으로 옮기고 나머지 행의 순서를 유지하는 순열의 부호는 $(-1)^{\sum_{s=1}^k(i_s-s)}$이다. 실제로 $i_s$번째 위치의 행을 $s$번째 위치까지 이동시키는 과정에 $i_s-s$번의 인접 교환이 필요하다. 열 집합 $J$도 동일한 방식으로 옮기면 부호의 곱은

$$(-1)^{\sum I+\sum J-k(k+1)}=(-1)^{\sum I+\sum J}$$

이다. 옮긴 뒤 해당 묶음의 순열은 첫 $k$개 행을 첫 $k$개 열에 대응시키고, 나머지 행을 나머지 열에 대응시킨다. 두 블록 내부의 순열 선택은 서로 독립이며 그 곱 항의 합은 $\det A[I,J]\det A[I^c,J^c]$로 분리된다. 모든 $J$에 대해 합하면 결론을 얻는다. $\square$

$k=1$이면 일반 여인수 전개다. $k=0,n$의 경우도 빈 소행렬의 행렬식 1이라는 규약으로 성립한다.

### 3.4. 주소행렬식 (principal minor)과 선도 주소행렬식

정사각행렬에서 행과 열에 같은 인덱스 집합을 선택한 소행렬 $A[I,I]$를 주소행렬(principal submatrix)이라 하고, $\det A[I,I]$를 주소행렬식 또는 주 소행렬식(principal minor)이라 한다. 특히 $I=\{1,\ldots,k\}$이면 선도 주소행렬식(leading principal minor)이다.

**예제 3.3.**

$$A=\begin{pmatrix}2&1&0\\1&3&2\\0&2&4\end{pmatrix}$$

의 2차 주소행렬식들은

$$\begin{vmatrix}2&1\\1&3\end{vmatrix}=5,\quad\begin{vmatrix}2&0\\0&4\end{vmatrix}=8,\quad\begin{vmatrix}3&2\\2&4\end{vmatrix}=8$$

이다. 이 중 선도 2차 주소행렬식은 첫 번째 5뿐이다. 주소행렬식 전부와 선도 주소행렬식들만을 구별해야 한다. 이는 06장의 양정치·양반정치 판정 조건에 직접 사용된다.

**정리 3.3 (주소행렬식의 합).** 모든 $n\times n$ 행렬에 대해

$$\boxed{\det(tI_n+A)=\sum_{k=0}^n t^{n-k}\sum_{\substack{I\subseteq[n]\\|I|=k}}\det A[I,I].}$$

**증명.** $tI+A$의 $j$번째 열은 $te_j+a_j$이다. 다중선형성으로 각 열에서 둘 중 하나를 선택한 $2^n$개 항으로 전개한다. $A$의 열을 선택한 인덱스가 $I$이면 $t$의 인수는 $t^{n-|I|}$이다. Leibniz 전개에서 다른 열은 표준기저 열이므로 해당 열·행의 위치가 고정된다. 나머지 $I$에서만 순열이 움직이므로 그 행렬식 항은 정확히 $\det A[I,I]$이다. 인덱스 집합별로 합하면 된다. $\square$

특히 $t^{n-1}$ 계수는 $\sum_i a_{ii}$이고 상수항은 $\det A$이다. 05장의 특성다항식과 06장의 양정치성 판정에서 이 식을 사용한다.

## 4. Cauchy–Binet 정리와 계수의 소행렬식 판정

### 4.1. 직사각행렬의 곱에 대한 행렬식

곱의 행렬식 $\det(AB)=\det A\det B$는 $A,B$가 같은 크기의 정사각행렬일 때 성립한다. 그러나 $A\in F^{m\times n}$, $B\in F^{n\times m}$이면 $AB$는 정사각이어도 개별 행렬식은 정의되지 않을 수 있다. Cauchy–Binet 정리가 이 경우의 곱 행렬식을 표현한다.

**정리 4.1 (Cauchy–Binet).** $A\in F^{m\times n}$, $B\in F^{n\times m}$이고 $m\le n$이면

$$\boxed{\det(AB)=\sum_{\substack{J\subseteq[n]\\|J|=m}}\det A[:,J]\det B[J,:].}$$

기호 $:$는 해당 행 또는 열 전체를 뜻한다. $m>n$이면 $r(AB)\le n<m$이므로 $\det(AB)=0$이고, 오른쪽 역시 빈 합 0으로 해석할 수 있다. $m=n$이면 선택할 수 있는 집합 $J$는 $[n]$뿐이므로 일반 곱셈법칙이 나온다.

**증명.** $a_i$를 $A$의 $i$번째 열이라 하고 $B=(b_{ij})$라 하자. $AB$의 $j$번째 열은 $\sum_{i=1}^n b_{ij}a_i$이다. 행렬식의 다중선형성을 적용하면

$$\begin{aligned}
\det(AB)&=\det\left[\sum_i b_{i1}a_i\ \cdots\ \sum_i b_{im}a_i\right]\\
&=\sum_{i_1=1}^n\cdots\sum_{i_m=1}^n\left(\prod_{j=1}^m b_{i_jj}\right)\det[a_{i_1}\ \cdots\ a_{i_m}].
\end{aligned}$$

동일한 인덱스가 둘 이상 있으면 두 열이 같아 행렬식이 0이다. 따라서 서로 다른 $m$개의 인덱스만 남는다. 오름차순 집합 $J=\{j_1<\cdots<j_m\}$를 고정하면 가능한 순서는 $(j_{\sigma(1)},\ldots,j_{\sigma(m)})$ ($\sigma\in S_m$)이다. 열 교환 법칙에 따라

$$\det[a_{j_{\sigma(1)}}\ \cdots\ a_{j_{\sigma(m)}}]=\text{sgn}(\sigma)\det A[:,J].$$

그러므로 동일한 $J$의 항들을 합하면

$$\det A[:,J]\sum_{\sigma\in S_m}\text{sgn}(\sigma)\prod_{\ell=1}^m b_{j_{\sigma(\ell)},\ell}=\det A[:,J]\det B[J,:].$$

마지막 등식은 Leibniz 공식을 열 기준으로 쓴 것이다. 모든 집합 $J$에 대해 합하면 결과를 얻는다. $\square$

**예제 4.1.**

$$A=\begin{pmatrix}1&2&0\\0&1&3\end{pmatrix},\qquad B=\begin{pmatrix}2&1\\1&0\\-1&2\end{pmatrix}.$$

직접 곱하면 $AB=\begin{pmatrix}4&1\\-2&6\end{pmatrix}$이므로 행렬식은 26이다. Cauchy–Binet 정리로 구하면

| $J$ | $\det A[:,J]$ | $\det B[J,:]$ | 곱 |
|---|---:|---:|---:|
| $\{1,2\}$ | 1 | -1 | -1 |
| $\{1,3\}$ | 3 | 5 | 15 |
| $\{2,3\}$ | 6 | 2 | 12 |

총합은 $-1+15+12=26$이다. 직접 계산과 일치한다. 중요한 점은 각 항에서 $A$의 열 인덱스와 $B$의 행 인덱스를 같은 집합 $J$로 선택한다는 것이다.

### 4.2. 일반적인 곱의 소행렬식

$A\in F^{m\times n}$, $B\in F^{n\times p}$이고 $I\subseteq[m],J\subseteq[p]$가 각각 $k$개의 원소를 갖는다고 하자. $(AB)[I,J]=A[I,:]B[:,J]$이므로 정리 4.1을 적용하여

$$\boxed{\det((AB)[I,J])=\sum_{\substack{K\subseteq[n]\\|K|=k}}\det A[I,K]\det B[K,J]}$$

를 얻는다. 이는 곱의 임의의 $k$차 소행렬식을 계산하는 식이다.

### 4.3. Gram 행렬의 행렬식

$X\in F^{n\times p}$ ($F=\mathbb R,\mathbb C$, $n\ge p$)이면 $X^*X\in F^{p\times p}$이다. Cauchy–Binet 정리에서 $A=X^*$, $B=X$를 대입하면

$$\begin{aligned}\det(X^*X)&=\sum_{\substack{I\subseteq[n]\\|I|=p}}\det(X[I,:]^*)\det X[I,:]\\&=\sum_{|I|=p}|\det X[I,:]|^2.\end{aligned}$$

여기서 $\det(M^*)=\overline{\det M}$은 Leibniz 공식의 계수가 실수인 $\pm1$이고 전치가 행렬식을 보존한다는 사실에서 성립한다.

따라서 Gram 행렬의 행렬식은 항상 음이 아니며, 적어도 하나의 $p$차 소행렬식이 0이 아닐 때에만 양수다. 02장에 의해 이 조건은 $r(X)=p$와 동치다. 행렬의 열들이 만드는 $p$차 평행육면체의 부피의 제곱이 $\det(X^*X)$라는 해석은 04·06장의 내적과 Gram–Schmidt 이론으로 일반화한다.

**예제 4.2.**

$$X=\begin{pmatrix}1&0\\1&1\\0&2\end{pmatrix},\qquad X^TX=\begin{pmatrix}2&1\\1&5\end{pmatrix}.$$

그 행렬식은 9이다. 세 행 인덱스 쌍에 대응하는 소행렬식은 각각 1,2,2이므로 $1^2+2^2+2^2=9$로 일치한다.

### 4.4. 계수와 비영 소행렬식의 최대 차수

**정리 4.2.** $A\in F^{m\times n}$의 계수가 $r$일 필요충분조건은 $r$차 비영 소행렬식이 존재하고 모든 $(r+1)$차 소행렬식이 0인 것이다. 두 차수 중 행렬 크기를 넘는 차수의 조건은 공허하게 성립한다. $r=0$은 영행렬에 대응한다.

**증명.** $k$차 소행렬식 $\det A[I,J]\ne0$이면 해당 $k$개의 열은 독립이다. 실제로 $\sum_{j\in J}c_ja_j=0$인 관계를 선택한 행 집합 $I$로 제한하면 $A[I,J]c=0$이다. 이 소행렬은 가역이므로 모든 $c_j=0$이다. 따라서 $r(A)\ge k$이다.

반대로 행렬의 계수가 $k$ 이상이면 독립인 $k$개의 열을 선택하여 $C\in F^{m\times k}$를 만든다. 02장의 행계수–열계수 정리에 의해 $r(C^T)=k$, 즉 $C$에서 독립인 $k$개의 행을 선택할 수 있다. 이 행들과 방금 선택한 열들이 만드는 $k\times k$ 소행렬은 최대계수이므로 행렬식이 0이 아니다. 따라서 $k$차 비영 소행렬식이 존재하는 조건과 $r(A)\ge k$인 조건이 동치다. $k=r,r+1$을 적용하면 정리의 필요성과 충분성을 모두 얻는다. $r=0$에서는 모든 1차 소행렬식, 즉 모든 원소가 0인 경우이다. $\square$

이 정리는 주소행렬식(principal minors)만 조사하면 된다는 뜻이 아니다. 임의 행·열 집합을 선택한 모든 소행렬식을 고려한다. 예를 들어 $A=\begin{pmatrix}0&1\\0&0\end{pmatrix}$는 계수 1이지만 두 1차 주소행렬식이 모두 0이다. 이는 일반행렬에서 대각과 계수를 혼동하면 안 되는 이유다.

## 5. 역행렬, 수반행렬과 크래머 공식

### 5.1. 여인수행렬과 고전적 수반행렬

**정의 5.1.** 정사각행렬 $A$의 여인수행렬은 $C=(c_{ij})$이고, 고전적 수반행렬(adjugate)은 그 전치이다.

$$\text{adj}A=C^T,\qquad(\text{adj}A)_{ij}=c_{ji}.$$

한국어에서 수반이라는 말이 내적에 대한 수반사상(adjoint)에도 쓰인다. 여기서는 반드시 $\text{adj}A$와 켤레전치 $A^*$를 기호로 구별한다. 이 둘은 정의가 다르고 일반적으로 서로 같지 않다. 예를 들어 $A=\text{diag}(2,3)$이면 $A^*=\text{diag}(2,3)$이지만 $\text{adj}A=\text{diag}(3,2)$이다.

**정리 5.1.** 모든 정사각행렬에 대해

$$\boxed{A\text{adj}A=\text{adj}A\,A=(\det A)I_n.}$$

**증명.** 곱의 $(i,j)$ 성분은

$$[A\text{adj}A]_{ij}=\sum_{k=1}^n a_{ik}c_{jk}.$$

$i=j$이면 $j$행에 대한 라플라스 전개이므로 $\det A$이다. $i\ne j$이면 $A$의 $j$행을 $i$행으로 교체한 행렬의 $j$행 전개와 같다. 교체한 행 자체를 삭제하면 원래와 동일한 소행렬이므로 여인수 $c_{jk}$는 그대로 유지된다. 그러나 이 행렬에는 동일한 두 행이 있으므로 행렬식이 0이다. 따라서 $A\text{adj}A=(\det A)I$이다. 열에 같은 논리를 적용하면 $\text{adj}A\,A=(\det A)I$도 얻는다. $\square$

이 항등식은 $A$가 특이한 경우에도 성립한다. 가역성은 아직 가정하지 않았다.

**따름정리 5.1 (여인수에 의한 역행렬).** $\det A\ne0$이면

$$\boxed{A^{-1}=\frac{\text{adj}A}{\det A},\qquad (A^{-1})_{ij}=\frac{c_{ji}}{\det A}.}$$

여인수의 행·열 인덱스가 바뀌는 이유는 여인수행렬을 전치했기 때문이다.

**예제 5.1.**

$$A=\begin{pmatrix}2&1\\1&3\end{pmatrix},\quad C=\begin{pmatrix}3&-1\\-1&2\end{pmatrix},\quad\det A=5.$$

따라서 $A^{-1}=\frac15\begin{pmatrix}3&-1\\-1&2\end{pmatrix}$이다. 직접 곱하면 $AA^{-1}=I_2$이다. 일반적으로 $A=\begin{pmatrix}a&b\\c&d\end{pmatrix}$의 여인수행렬은 $\begin{pmatrix}d&-c\\-b&a\end{pmatrix}$이고 수반행렬은 $\begin{pmatrix}d&-b\\-c&a\end{pmatrix}$이다. $ad-bc\ne0$이면 이를 행렬식으로 나누어 역행렬을 구한다.

**예제 5.2 (3차 역행렬).**

$$A=\begin{pmatrix}1&2&0\\0&1&3\\0&0&1\end{pmatrix}$$

의 행렬식은 대각곱 1이다. $c_{11}=1,c_{21}=-2,c_{31}=6$이고 전체 여인수행렬은

$$C=\begin{pmatrix}1&0&0\\-2&1&0\\6&-3&1\end{pmatrix}.$$

따라서

$$A^{-1}=C^T=\begin{pmatrix}1&-2&6\\0&1&-3\\0&0&1\end{pmatrix}.$$

원래 행렬과 곱하면 비대각 성분은 $-2+2=0$, $6-6=0$, $-3+3=0$이고 대각 성분은 1이므로 검산된다.

### 5.2. 특이행렬의 수반행렬과 계수

**정리 5.2.** $n\ge2$인 정사각행렬 $A$에 대해

$$r(\text{adj}A)=\begin{cases}n,&r(A)=n,\\1,&r(A)=n-1,\\0,&r(A)\le n-2.\end{cases}$$

**증명.** 가역이면 $\text{adj}A=(\det A)A^{-1}$이므로 계수는 $n$이다. $r(A)=n-1$이면 정리 4.2에 의해 적어도 하나의 $(n-1)$차 소행렬식이 0이 아니므로 수반행렬은 영행렬이 아니다. 그런데 $A\text{adj}A=0$이므로 수반행렬의 모든 열은 $\ker A$에 속한다. 이 핵의 차원은 1이므로 수반행렬의 계수는 정확히 1이다. $r(A)\le n-2$이면 모든 $(n-1)$차 소행렬식이 0이어서 모든 여인수가 0이다. $\square$

특이행렬의 수반행렬이 항상 0인 것은 아니다. $A=\text{diag}(1,0)$이면 $\text{adj}A=\text{diag}(0,1)$이다. 1차 행렬에서는 빈 행렬식 규약으로 $\text{adj}(a)=(1)$이므로 별도로 이해한다.

### 5.3. 크래머 공식 (Cramer's rule)

**정리 5.3.** $A=[a_1\ \cdots\ a_n]$가 가역이고 $Ax=b$라 하자. $A_j(b)$를 $A$의 $j$번째 열만 $b$로 교체한 행렬이라 하면 유일해는

$$\boxed{x_j=\frac{\det A_j(b)}{\det A}\quad(j=1,\ldots,n).}$$

**증명.** $b=Ax=\sum_{i=1}^n x_i a_i$를 $j$번째 열에 대입하고 다중선형성을 이용한다.

$$\begin{aligned}\det A_j(b)&=\det[a_1\ \cdots\ \sum_i x_i a_i\ \cdots\ a_n]\\&=\sum_i x_i\det[a_1\ \cdots\ a_i\ \cdots\ a_n].\end{aligned}$$

$i\ne j$이면 이미 $i$번째 열에 동일한 $a_i$가 있으므로 그 항은 0이다. $i=j$인 항만 남으므로 $\det A_j(b)=x_j\det A$이다. $\det A\ne0$을 이용하여 나누면 공식이 성립한다. $\square$

**예제 5.3.** $2x+y=5$, $x+3y=7$에 대해

$$A=\begin{pmatrix}2&1\\1&3\end{pmatrix},\quad A_1(b)=\begin{pmatrix}5&1\\7&3\end{pmatrix},\quad A_2(b)=\begin{pmatrix}2&5\\1&7\end{pmatrix}.$$

$\det A=5$, $\det A_1(b)=8$, $\det A_2(b)=9$이므로 $x=8/5$, $y=9/5$이다. $2x+y=16/5+9/5=5$, $x+3y=8/5+27/5=7$이므로 검산된다. $\det A=0$이면 분모가 0이므로 크래머 공식을 사용할 수 없고, 해의 존재 여부는 02장의 계수 조건으로 판단해야 한다.

### 5.4. 역행렬의 연산과 행렬식

가역 정사각행렬에 대하여 다음이 성립한다.

$$\begin{aligned}
(AB)^{-1}&=B^{-1}A^{-1},\\
(A^T)^{-1}&=(A^{-1})^T,\\
(A^*)^{-1}&=(A^{-1})^*,\\
\det(A^{-1})&=\frac1{\det A}.
\end{aligned}$$

첫째는 $(AB)(B^{-1}A^{-1})=I$와 반대 순서의 곱을 확인하면 된다. 둘째·셋째는 $AA^{-1}=A^{-1}A=I$를 전치 또는 켤레전치한다. 마지막은 $\det(AA^{-1})=1$에서 나온다. 역행렬 계산의 기본 성질은 01–02장과 연결된다.

정사각행렬 $A,B$에서 $AB=I$이면 $\det A\det B=1$이므로 둘 다 가역이고 $B=A^{-1}$이기에 $BA=I$이다. 직사각행렬에서는 한쪽 역만 존재할 수 있다. $A=(1\ \ 0)$, $B=(1,0)^T$이면 $AB=I_1$이지만 $BA=\text{diag}(1,0)\ne I_2$이다.

### 5.5. 병렬합 항등식

**정리 5.4.** 같은 크기의 $A,B$가 가역이고 $A+B$도 가역이면

$$\boxed{(A^{-1}+B^{-1})^{-1}=A(A+B)^{-1}B=B(A+B)^{-1}A.}$$

**증명.** 실제로

$$\begin{aligned}
A^{-1}(A+B)B^{-1}&=B^{-1}+A^{-1},\\
B^{-1}(A+B)A^{-1}&=B^{-1}+A^{-1}.
\end{aligned}$$

각각의 인수는 가역이므로 역을 취해 인수의 순서를 뒤집으면 두 표현을 얻는다. 이 논리는 $AB=BA$를 가정하지 않는다. 또한 $A,B$가 가역일 때 $A^{-1}+B^{-1}$의 가역성은 $A+B$의 가역성과 동치다. $\square$

## 6. Vandermonde 행렬식과 특수 행렬식

### 6.1. Vandermonde 행렬의 정의

실수 혹은 복소수 $t_1,\ldots,t_n$에 대해

$$V=\begin{pmatrix}1&t_1&t_1^2&\cdots&t_1^{n-1}\\1&t_2&t_2^2&\cdots&t_2^{n-1}\\\vdots&\vdots&\vdots&&\vdots\\1&t_n&t_n^2&\cdots&t_n^{n-1}\end{pmatrix}$$

를 Vandermonde 행렬이라 한다. $i$행은 다항식의 계수벡터를 $t_i$에서 평가하는 범함수의 행렬표현이다. 따라서 $Va=y$는 $p(t_i)=y_i$인 다항식의 계수 $a$를 구하는 문제다.

**정리 6.1 (Vandermonde 행렬식).**

$$\boxed{\det V=\prod_{1\le i<j\le n}(t_j-t_i).}$$

**증명 (행·열 소거와 귀납).** $n=1$이면 행렬식은 1이며 빈 곱과 같다. $n\ge2$이라 하자. 열 인덱스를 $C_1,\ldots,C_n$이라 할 때 큰 인덱스부터 $C_j\leftarrow C_j-t_1 C_{j-1}$을 $j=n,n-1,\ldots,2$ 순으로 적용한다. 이 순서에서는 $C_{j-1}$이 아직 변경되지 않았으므로 $i$행의 새 성분은

$$t_i^{j-1}-t_1t_i^{j-2}=(t_i-t_1)t_i^{j-2}.$$

첫째 행은 $(1,0,\ldots,0)$이 된다. 여인수 전개로 첫째 행과 첫째 열을 삭제하면 $i=2,\ldots,n$인 각 행에서 $(t_i-t_1)$이 공통인수로 나타난다. 따라서

$$\det V_n(t_1,\ldots,t_n)=\left(\prod_{i=2}^n(t_i-t_1)\right)\det V_{n-1}(t_2,\ldots,t_n).$$

귀납가정에 의해 뒤의 행렬식은 $\prod_{2\le i<j\le n}(t_j-t_i)$이다. 두 곱을 합치면 원하는 식이다. 행렬식 계산 중 0으로 나누지 않았으므로 $t_i$가 같은 경우에도 공식은 성립한다. $\square$

**예제 6.1.** $t_1=0,t_2=1,t_3=3$이면

$$V=\begin{pmatrix}1&0&0\\1&1&1\\1&3&9\end{pmatrix},\quad\det V=(1-0)(3-0)(3-1)=6.$$

실제로 첫 행으로 전개하면 $9-3=6$이다. 따라서 세 입력값에서 주어진 함숫값을 지나는 차수 2 이하 다항식의 계수는 유일하다. 이는 07장의 다항식 보간과 연결된다. 단, 가역성과 수치적 안정성은 다른 개념이다. 입력값들이 매우 가까워지면 Vandermonde 행렬은 가역이더라도 수치적으로 불안정할 수 있다.

### 6.2. 켤레전치, 유니터리행렬과 멱등행렬의 행렬식

Leibniz 공식으로 $\det\bar A=\overline{\det A}$이고 전치 불변성으로

$$\det A^*=\overline{\det A}.$$

실수 직교행렬 $Q$는 $Q^TQ=I$이므로 $(\det Q)^2=1$이다. 

> 직교행렬(Orthogonal matrix): 전치 행렬이 곧 역행렬과 같은 실수 정사각행렬로, 즉 $Q^T Q = Q Q^T = I$ (또는 $Q^T = Q^{-1}$)를 만족하는 행렬  
> 직교행렬은 실수행렬 버전, 유니터리 행렬은 복소행렬 버전으로, 두 조건 모두 열벡터들이 해당 공간의 표준내적에서 정규직교한다는 뜻이다.

따라서 $\det Q=\pm1$이다. 복소 유니터리행렬 $U$에서는 $U^*U=I$이므로 $|\det U|^2=1$, 즉 $|\det U|=1$이다. 복소수의 경우 반드시 $\det U=\pm1$인 것은 아니다. 예를 들어 $U=(i)$는 유니터리이고 행렬식은 $i$이다.

멱등행렬 $P^2=P$에서는 $(\det P)^2=\det P$이므로 $\det P$는 0 또는 1이다. 가역 멱등행렬에서는 $P^{-1}P^2=P^{-1}P$에서 $P=I$가 된다. 따라서 항등행렬이 아닌 멱등행렬은 특이다.

## 7. 대각합 (trace)과 행렬의 스칼라 표현

### 7.1. 정의 및 기본 성질

**정의 7.1.** 정사각행렬 $A\in F^{n\times n}$에 대해

$$\text{tr}A=\sum_{i=1}^n a_{ii}$$

를 대각합(trace)이라 한다. 행렬식과는 다른 스칼라 함수다. 행렬식과 달리 대각합은 행렬 전체에 대한 선형사상이다.

$$\text{tr}(aA+bB)=a\text{tr}A+b\text{tr}B.$$

이는 $\sum_i(aa_{ii}+bb_{ii})=a\sum_i a_{ii}+b\sum_i b_{ii}$에서 직접 성립한다. 또한 $\text{tr}I_n=n$이고, $\text{tr}A^T=\text{tr}A$, $\text{tr}A^*=\overline{\text{tr}A}$이다.

### 7.2. 곱의 순환성 (cyclic property)

**정리 7.1.** $A\in F^{m\times n}$, $B\in F^{n\times m}$이면

$$\boxed{\text{tr}(AB)=\text{tr}(BA).}$$

**증명.** 두 곱은 각각 $m\times m$, $n\times n$이다.

$$\text{tr}(AB)=\sum_{i=1}^m\sum_{j=1}^n a_{ij}b_{ji}=\sum_{j=1}^n\sum_{i=1}^m b_{ji}a_{ij}=\text{tr}(BA).$$

유한합의 순서를 바꾸고 스칼라곱의 교환법칙을 사용하였다. $\square$

따라서 $A\in F^{m\times n}$, $B\in F^{n\times p}$, $C\in F^{p\times m}$이면

$$\text{tr}(ABC)=\text{tr}(BCA)=\text{tr}(CAB).$$

이는 $A(BC)$와 $(BC)A$에 첫 정리를 적용한 것이다. 일반적으로 여러 행렬 곱의 대각합에서는 인수들의 **순환적 이동**만 허용되며 임의의 교환은 허용되지 않는다.

**반례 7.1.** $A=E_{12},B=E_{21},C=E_{11}$인 $2\times2$ 행렬을 생각하자. $AB=E_{11}$이므로 $ABC=E_{11}$이다. 반면 $AC=E_{12}E_{11}=0$이므로 $ACB=0$이다. 따라서 $\text{tr}(ABC)=1\ne0=\text{tr}(ACB)$이다.

**따름정리 7.1.** 가역 $P$에 대해 $\text{tr}(P^{-1}AP)=\text{tr}(APP^{-1})=\text{tr}A$이다. 따라서 자기사상의 대각합은 기저의 선택과 무관하다. 05장에서는 대각합이 대수적 중복도를 포함한 고윳값의 합이고 행렬식이 고윳값의 곱이라는 사실을 특성다항식으로 증명한다.

### 7.3. 대각합을 이용한 쌍선형식·Frobenius 내적

$A\in F^{m\times n}$, $x\in F^m$, $y\in F^n$이면 $x^*Ay$는 스칼라다. $Ayx^*\in F^{m\times m}$이고

$$\boxed{x^*Ay=\text{tr}(Ayx^*).}$$

이는 $1\times1$ 행렬 $x^*(Ay)$의 대각합에 정리 7.1을 적용한 결과다. 특수하게 $m=n$, $y=x$이면

$$x^*Ax=\text{tr}(Axx^*)=\sum_{i,j}\overline{x_i}a_{ij}x_j.$$

동일한 크기의 $A,B\in F^{m\times n}$ ($F=\mathbb R,\mathbb C$)에서는

$$\text{tr}(A^*B)=\sum_{i=1}^m\sum_{j=1}^n\overline{a_{ij}}b_{ij}$$

가 성립한다. 이것이 행렬공간의 Frobenius 내적이다. 특히

$$\text{tr}(A^*A)=\sum_{i,j}|a_{ij}|^2\ge0$$

이고 등호는 $A=0$일 때에만 성립한다. 노름과 행렬 부등식은 06장에서 자세히 다룬다.

**예제 7.1.** $A=\begin{pmatrix}2&1\\1&3\end{pmatrix}$, $x=(1,2)^T$이면 $Ax=(4,7)^T$라서 $x^TAx=18$이다. 한편 $xx^T=\begin{pmatrix}1&2\\2&4\end{pmatrix}$, $Axx^T=\begin{pmatrix}4&8\\7&14\end{pmatrix}$이므로 대각합은 $4+14=18$이다. 통계학에서 이차형식의 기댓값을 대각합으로 바꿀 때 이용하는 기본 등식이다.

### 7.4. 대각합과 계수를 혼동하지 않는 이유

멱등행렬 $P$에서는 02장의 직합 분해 $F^n=\text{im}P\oplus\ker P$에 맞는 기저에서 $P$의 행렬이 $\text{diag}(I_r,0)$이 된다. 닮음 불변성에 따라 $\text{tr}P=r(P)$이다($F=\mathbb R,\mathbb C$). 반대로 계수와 대각합이 같아도 멱등행렬일 필요는 없다.

예를 들어 $A=\text{diag}(3,-1)$이면 $r(A)=2$, $\text{tr}A=2$이지만 $A^2=\text{diag}(9,1)\ne A$이다. 따라서 대각합을 일반적인 계수 계산법으로 사용할 수 없다.

## 8. 블록행렬의 연산

### 8.1. 블록의 분할과 크기

블록행렬(block matrix)은 기존 행렬의 행과 열을 여러 묶음으로 나누어 소행렬 배열로 표현한 것이다. 새로운 종류의 행렬이 아니라 한 행렬을 구조적으로 바라보는 방법이다.

$$M=\begin{pmatrix}A&B\\C&D\end{pmatrix},\qquad A\in F^{p\times q},\ B\in F^{p\times s},\ C\in F^{r\times q},\ D\in F^{r\times s}.$$

전체 행렬의 크기는 $(p+r)\times(q+s)$이다. 같은 블록 행에 있는 소행렬의 행 수는 같아야 하고, 같은 블록 열에 있는 소행렬의 열 수는 같아야 한다. 대각 블록이 반드시 정사각일 필요는 없지만 아래의 블록 삼각행렬 및 Schur 보완에서는 대각 블록을 정사각으로 가정한다.

### 8.2. 덧셈·곱셈·전치

같은 방식으로 분할된 행렬끼리는 대응 위치의 블록을 더하고 스칼라배한다. 두 블록행렬이 곱셈에 적합하게 분할되었다면

$$\boxed{\begin{pmatrix}A&B\\C&D\end{pmatrix}\begin{pmatrix}E&F_1\\G&H\end{pmatrix}=\begin{pmatrix}AE+BG&AF_1+BH\\CE+DG&CF_1+DH\end{pmatrix}.}$$

**유도.** 첫 번째 블록 열 $\begin{pmatrix}E\\G\end{pmatrix}$에 왼쪽 행렬을 적용하면 $\begin{pmatrix}AE+BG\\CE+DG\end{pmatrix}$이다. 두 번째 블록 열에도 같은 방법을 적용하면 위 식이 된다. 이는 성분별 행렬곱의 합을 블록 경계에 따라 나누었을 뿐이다. 블록을 스칼라처럼 취급할 때도 곱의 순서와 크기를 반드시 유지해야 한다.

전치와 켤레전치에서는 블록의 위치가 바뀌고 개별 블록의 전치 또는 켤레전치도 취한다.

$$M^T=\begin{pmatrix}A^T&C^T\\B^T&D^T\end{pmatrix},\qquad M^*=\begin{pmatrix}A^*&C^*\\B^*&D^*\end{pmatrix}.$$

**예제 8.1.** $A=\begin{pmatrix}1&2\\3&4\end{pmatrix}$, $B=(1,0)^T$, $C=(0\ \ 2)$, $D=(5)$로 분할하고 $x=(2,-1)^T$, $y=3$이라 하면

$$Ax+By=(0,2)^T+(3,0)^T=(3,2)^T,\quad Cx+Dy=-2+15=13.$$

따라서 $M\begin{pmatrix}x\\y\end{pmatrix}=(3,2,13)^T$이다. 전체 $3\times3$ 행렬로 곱해도 같은 결과가 나온다.

### 8.3. 블록 대각·삼각행렬의 행렬식

**정리 8.1.** $A\in F^{p\times p}$, $D\in F^{q\times q}$이면

$$\boxed{\det\begin{pmatrix}A&B\\0&D\end{pmatrix}=\det A\det D,\qquad\det\begin{pmatrix}A&0\\C&D\end{pmatrix}=\det A\det D.}$$

**증명.** 상삼각 블록행렬에서는 아래쪽 $q$개 행의 순열 항이 비영이려면 그 행들이 뒤쪽 $q$개 열을 선택해야 한다. 따라서 위쪽 $p$개 행은 앞쪽 $p$개 열을 모두 선택해야 한다. 두 블록 내부의 순열은 독립이며, 서로 다른 블록 사이의 역전은 발생하지 않는다. 따라서 Leibniz 합은 각각 $\det A$, $\det D$의 곱으로 분리된다. 하삼각의 경우 전치 불변성으로 동일한 결론을 얻는다. $\square$

블록 대각행렬은 두 비대각블록이 0인 특수한 경우다. 여러 블록에서도 반복하여 $\det(\text{diag}(A_1,\ldots,A_k))=\prod_i\det A_i$를 얻는다. 어떤 대각 블록도 가역일 필요가 없다.

**주의.** 일반적인 블록행렬에서는 $\det\begin{pmatrix}A&B\\C&D\end{pmatrix}=\det(AD-BC)$라고 쓸 수 없다. 스칼라 블록인 2차 행렬에서는 맞지만 일반 행렬 블록에서는 곱이 비가환이어서 잘못된 공식이 될 수 있다. 정확한 관계는 아래 Schur 보완으로 얻는다.

예를 들어 $A=I_2$, $B=E_{12}$, $C=E_{21}$, $D=\text{diag}(2,3)$이면 $BC=E_{11}$, $CB=E_{22}$이다. 실제 블록 소거로

$$\det M=\det(D-CB)=\det\text{diag}(2,2)=4$$

이지만 $\det(AD-BC)=\det\text{diag}(1,3)=3$이다. 따라서 블록식에서 스칼라의 곱셈 순서를 적용하는 것은 허용되지 않는다.

## 9. Schur 보완 (Schur complement)

### 9.1. 일부 변수를 먼저 제거한다는 의미

$$M=\begin{pmatrix}A&B\\C&D\end{pmatrix},\quad A\in F^{p\times p},\ D\in F^{q\times q},\ B\in F^{p\times q},\ C\in F^{q\times p}$$

로 놓자. 블록 연립방정식은

$$\begin{cases}Ax+By=f,\\Cx+Dy=g\end{cases}$$

이다. $A$가 가역이면 첫 식을 $x=A^{-1}(f-By)$로 정리할 수 있다. 이를 두 번째 식에 대입하면

$$CA^{-1}f-CA^{-1}By+Dy=g,$$

$$\boxed{(D-CA^{-1}B)y=g-CA^{-1}f.}$$

**정의 9.1.** $A$가 가역일 때 $M$에서 $A$에 대한 Schur 보완은

$$\boxed{S_A=D-CA^{-1}B\in F^{q\times q}.}$$

이다. $D$가 가역일 때에는 $y=D^{-1}(g-Cx)$를 첫 식에 대입하여 다른 Schur 보완

$$\boxed{S_D=A-BD^{-1}C\in F^{p\times p}}$$

을 얻는다. 이름에 사용한 첨자 $A,D$는 먼저 제거한 블록을 가리킨다. Schur 보완은 해당 변수를 소거한 뒤 남는 방정식의 계수행렬이다.

### 9.2. 블록 소거와 분해

**정리 9.1.** $A$가 가역이면

$$\boxed{\begin{pmatrix}I_p&0\\-CA^{-1}&I_q\end{pmatrix}M\begin{pmatrix}I_p&-A^{-1}B\\0&I_q\end{pmatrix}=\begin{pmatrix}A&0\\0&S_A\end{pmatrix}.}$$

**증명.** 왼쪽을 먼저 계산하면

$$\begin{pmatrix}I&0\\-CA^{-1}&I\end{pmatrix}\begin{pmatrix}A&B\\C&D\end{pmatrix}=\begin{pmatrix}A&B\\-CA^{-1}A+C&-CA^{-1}B+D\end{pmatrix}=\begin{pmatrix}A&B\\0&S_A\end{pmatrix}.$$

여기에 오른쪽 블록을 곱하면

$$\begin{pmatrix}A&B\\0&S_A\end{pmatrix}\begin{pmatrix}I&-A^{-1}B\\0&I\end{pmatrix}=\begin{pmatrix}A&-AA^{-1}B+B\\0&S_A\end{pmatrix}=\begin{pmatrix}A&0\\0&S_A\end{pmatrix}.$$

두 소거행렬은 블록 삼각형이고 대각블록이 단위행렬이므로 가역이다. 역은 비대각블록의 부호를 반대로 바꾼 행렬이다. $\square$

위 식을 정리하면 다음 블록 분해도 얻는다.

$$M=\begin{pmatrix}I&0\\CA^{-1}&I\end{pmatrix}\begin{pmatrix}A&0\\0&S_A\end{pmatrix}\begin{pmatrix}I&A^{-1}B\\0&I\end{pmatrix}.$$

왼쪽과 오른쪽은 블록 단위 삼각행렬, 가운데는 블록 대각행렬이다. 블록 LU 분해의 기초가 되는 구조다.

### 9.3. 행렬식·계수·가역성

**따름정리 9.1.** $A$가 가역이면

$$\boxed{\det M=(\det A)(\det S_A),\qquad r(M)=p+r(S_A).}$$

**증명.** 정리 9.1의 양쪽 소거행렬은 행렬식이 1이므로 행렬의 곱셈법칙에서 $\det M=\det(\text{diag}(A,S_A))$이다. 블록 대각행렬의 행렬식은 각 블록의 곱이다. 또한 02장에서 가역인 왼쪽·오른쪽 곱은 계수를 보존하고 블록 대각행렬의 계수는 블록별 계수의 합임을 증명하였다. $r(A)=p$이므로 원하는 계수 공식을 얻는다. $\square$

특히 $M$이 가역일 필요충분조건은 $S_A$가 가역인 것이다. $D$가 가역일 때에는 대칭적인 계산으로

$$\det M=(\det D)(\det S_D),\qquad r(M)=q+r(S_D)$$

를 얻는다. 그러므로 $M$이 가역이기 위해 $A,D$가 모두 가역이어야 하는 것은 아니다. 하나의 가역 피벗 블록과 이에 대한 가역 Schur 보완이면 충분하다. 예를 들어 $\begin{pmatrix}0&1\\1&0\end{pmatrix}$는 가역이지만 두 대각 블록은 모두 0이고 위의 어느 피벗 선택도 불가능하므로 블록 재배열 또는 일반 소거법이 필요하다.

### 9.4. Schur 보완을 이용한 블록 역행렬

**정리 9.2.** $A$와 $S_A=D-CA^{-1}B$가 가역이면

$$\boxed{M^{-1}=\begin{pmatrix}A^{-1}+A^{-1}BS_A^{-1}CA^{-1}&-A^{-1}BS_A^{-1}\\-S_A^{-1}CA^{-1}&S_A^{-1}\end{pmatrix}.}$$

**증명.** 정리 9.1의 분해에서 각 인수의 역을 역순으로 곱한다.

$$M^{-1}=\begin{pmatrix}I&-A^{-1}B\\0&I\end{pmatrix}\begin{pmatrix}A^{-1}&0\\0&S_A^{-1}\end{pmatrix}\begin{pmatrix}I&0\\-CA^{-1}&I\end{pmatrix}.$$

오른쪽 두 행렬의 곱은

$$\begin{pmatrix}A^{-1}&0\\-S_A^{-1}CA^{-1}&S_A^{-1}\end{pmatrix}$$

이다. 왼쪽 마지막 인수를 곱하면 정리의 네 블록이 얻어진다. $\square$

**정리 9.3.** $D$와 $S_D=A-BD^{-1}C$가 가역이면

$$\boxed{M^{-1}=\begin{pmatrix}S_D^{-1}&-S_D^{-1}BD^{-1}\\-D^{-1}CS_D^{-1}&D^{-1}+D^{-1}CS_D^{-1}BD^{-1}\end{pmatrix}.}$$

**증명.** 이 경우 $y=D^{-1}g-D^{-1}Cx$이고

$$x=S_D^{-1}f-S_D^{-1}BD^{-1}g.$$

이를 $y$에 대입하면

$$y=-D^{-1}CS_D^{-1}f+(D^{-1}+D^{-1}CS_D^{-1}BD^{-1})g.$$

모든 우변 $(f,g)$에 적용되는 선형변환의 행렬을 작성하면 정리의 식이다. $\square$

두 공식은 블록의 역을 구할 때 어떤 블록을 피벗으로 선택하는지가 다르다. 조건을 만족하면 둘 다 같은 역행렬을 계산한다. 특이 블록에 대해 역을 임의로 일반화역으로 바꾸면 이 증명은 유지되지 않는다. 이러한 일반화에는 별도의 상공간 조건이 필요하며 06장의 일반화역행렬 이론과 연결된다.

**예제 9.1.**

$$M=\begin{pmatrix}2&1&1\\1&3&2\\3&1&4\end{pmatrix},\quad A=\begin{pmatrix}2&1\\1&3\end{pmatrix},\quad B=\begin{pmatrix}1\\2\end{pmatrix},\quad C=(3\ \ 1),\quad D=(4).$$

먼저 $\det A=5$, $A^{-1}=\frac15\begin{pmatrix}3&-1\\-1&2\end{pmatrix}$이므로

$$A^{-1}B=\frac15\begin{pmatrix}1\\3\end{pmatrix},\qquad CA^{-1}=\frac15(8\ \ -1),\qquad CA^{-1}B=\frac65.$$

따라서 $S_A=4-6/5=14/5$, $\det M=5\cdot14/5=14$이다. $S_A$가 비영이므로 가역이고 $S_A^{-1}=5/14$이다. 역행렬의 각 블록은

$$\begin{aligned}
A^{-1}+A^{-1}BS_A^{-1}CA^{-1}&=\frac15\begin{pmatrix}3&-1\\-1&2\end{pmatrix}+\frac1{70}\begin{pmatrix}8&-1\\24&-3\end{pmatrix}\\&=\begin{pmatrix}5/7&-3/14\\1/7&5/14\end{pmatrix},\\
-A^{-1}BS_A^{-1}&=\begin{pmatrix}-1/14\\-3/14\end{pmatrix},\\
-S_A^{-1}CA^{-1}&=(-4/7\ \ 1/14),\quad S_A^{-1}=5/14.
\end{aligned}$$

따라서

$$\boxed{M^{-1}=\frac1{14}\begin{pmatrix}10&-3&-1\\2&5&-3\\-8&1&5\end{pmatrix}.}$$

검산하면 원래 $M$과 분자의 정수행렬을 곱한 결과는 $14I_3$이다.

### 9.5. 자기수반 블록행렬과 합동 분해의 연결

$M=M^*$이면 $A=A^*$, $D=D^*$, $C=B^*$이다. $A$가 가역이면 $A^{-1}$도 자기수반이며 $S_A=D-B^*A^{-1}B$도 자기수반이다. 다음 분해는 정리 9.1의 특수한 경우다.

$$M=\begin{pmatrix}I&0\\B^*A^{-1}&I\end{pmatrix}\begin{pmatrix}A&0\\0&S_A\end{pmatrix}\begin{pmatrix}I&A^{-1}B\\0&I\end{pmatrix}.$$

첫 인수는 마지막 인수의 켤레전치이므로 닮음이 아니라 합동(congruence) 분해다. 이차형식을 전개하면

$$\begin{aligned}\begin{pmatrix}x\\y\end{pmatrix}^*M\begin{pmatrix}x\\y\end{pmatrix}&=x^*Ax+x^*By+y^*B^*x+y^*Dy\\&=(x+A^{-1}By)^*A(x+A^{-1}By)+y^*S_Ay.\end{aligned}$$

따라서 $A$가 양정치이면 $M$의 양정치성 또는 양반정치성을 $S_A$로 판정할 수 있다. 구체적으로 $A\succ0$일 때 $M\succ0\iff S_A\succ0$, $M\succeq0\iff S_A\succeq0$이다. 역방향은 위 완전제곱식의 각 항에서, 정방향은 $x=-A^{-1}By$로 선택하여 성립한다. 양정치성의 일반 판정 및 특이한 경우는 06장에서 다룬다. 통계학에서는 조건부 공분산과 분할 회귀계수의 계산에 이 구조를 사용한다(08장).

## 10. 저계수 갱신 (low-rank update)

### 10.1. 문제의 구조

$A\in F^{n\times n}$의 역을 알고 있을 때 작은 계수의 변화 $UV^*$가 더해진 행렬 $A+UV^*$의 행렬식 또는 역을 구하는 경우를 생각한다. 여기서 $U,V\in F^{n\times k}$이며 $r(UV^*)\le k$이다. $k\ll n$이면 $n$차원 계산을 $k$차원의 보조 문제로 바꾸는 가치가 있다. 복소수에서는 $V^*$를 사용하되 이 절의 대수적 공식은 켤레전치 대신 임의의 $k\times n$ 행렬을 사용해도 성립한다. 이 절의 표기에서는 $F=\mathbb R,\mathbb C$로 둔다.

### 10.2. Sylvester 행렬식 항등식

**정리 10.1.** $U\in F^{n\times k}$, $W\in F^{k\times n}$에 대해

$$\boxed{\det(I_n+UW)=\det(I_k+WU).}$$

**증명.** 다음 $(n+k)\times(n+k)$ 블록행렬을 생각한다.

$$M=\begin{pmatrix}I_n&U\\-W&I_k\end{pmatrix}.$$

왼쪽 위 블록 $I_n$을 피벗으로 삼으면 Schur 보완은 $I_k-(-W)I_nU=I_k+WU$이다. 따라서 $\det M=\det(I_k+WU)$이다. 오른쪽 아래 블록 $I_k$를 피벗으로 삼으면 Schur 보완은 $I_n-U I_k(-W)=I_n+UW$이다. 따라서 $\det M=\det(I_n+UW)$이다. 두 결과가 같으므로 정리의 식이 성립한다. $\square$

여기서는 $I_n+UW$나 $I_k+WU$의 가역성을 가정하지 않는다. 또한 02장의 Sylvester 계수부등식과 이름이 비슷하지만 이 정리는 행렬식에 관한 등식이다.

### 10.3. 행렬식 보조정리 (matrix determinant lemma)

**정리 10.2.** $A\in F^{n\times n}$가 가역이고 $U,V\in F^{n\times k}$이면

$$\boxed{\det(A+UV^*)=\det A\det(I_k+V^*A^{-1}U).}$$

**증명.** $A+UV^*=A(I_n+A^{-1}UV^*)$로 인수분해한다. 곱의 행렬식과 정리 10.1을 적용하면

$$\det(A+UV^*)=\det A\det(I_n+A^{-1}UV^*)=\det A\det(I_k+V^*A^{-1}U).\quad\square$$

따라서 $K=I_k+V^*A^{-1}U$라 하면

$$\boxed{A+UV^*\text{ 가역}\iff K\text{ 가역}.}$$

$A$가 이미 가역이라는 가정에서 성립하는 동치다. 저계수 변화 후에도 가역성이 유지될지는 $k$차원 행렬 $K$로 판정한다.

### 10.4. Woodbury 항등식의 직접 증명

**정리 10.3.** $A$와 $K=I_k+V^*A^{-1}U$가 가역이면

$$\boxed{(A+UV^*)^{-1}=A^{-1}-A^{-1}UK^{-1}V^*A^{-1}.}$$

**증명.** 오른쪽을 $G$라고 하자. 왼쪽에서 $A+UV^*$를 곱하면

$$\begin{aligned}
(A+UV^*)G&=I_n-UK^{-1}V^*A^{-1}+UV^*A^{-1}-UV^*A^{-1}UK^{-1}V^*A^{-1}\\
&=I_n+U\left[V^*A^{-1}-(I_k+V^*A^{-1}U)K^{-1}V^*A^{-1}\right]\\
&=I_n+U[V^*A^{-1}-KK^{-1}V^*A^{-1}]=I_n.
\end{aligned}$$

정사각행렬에서 한쪽 역이 존재하면 양쪽 역이 존재하므로 $G=(A+UV^*)^{-1}$이다. $\square$

이 등식은 일반적인 곱셈법칙을 이용한 증명이며 $A,U,V$가 서로 교환한다고 가정하지 않는다. $K$ 대신 $I_n+UV^*A^{-1}$을 역행렬화하는 것과는 계산 차원이 다르다. 분모 또는 보조 행렬의 가역조건을 빠뜨리면 정의되지 않는 식이 된다.

### 10.5. 일반형 Woodbury와 가중 갱신

**정리 10.4.** $A\in F^{n\times n}$, $C\in F^{k\times k}$가 가역이고 $U,V\in F^{n\times k}$라면

$$\begin{aligned}
\det(A+UCV^*)&=\det A\det C\det(C^{-1}+V^*A^{-1}U),\\
(A+UCV^*)^{-1}&=A^{-1}-A^{-1}U(C^{-1}+V^*A^{-1}U)^{-1}V^*A^{-1},
\end{aligned}$$

두 번째 식은 $H=C^{-1}+V^*A^{-1}U$가 가역일 때 성립한다.

**증명.** 정리 10.2, 10.3에서 $U$를 $UC$로 바꾼다. 그러면 보조행렬은 $K'=I_k+V^*A^{-1}UC=HC$이다. 따라서 $\det K'=\det H\det C$이고 $C(K')^{-1}=H^{-1}$이다. 이를 각각 대입하면 된다. $\square$

일반형에서는 $C^{-1}$이 나타나므로 $C$도 가역이라는 조건이 필요하다. 하지만 $C$가 특이어도 $UC$ 전체를 하나의 인수로 보고 $I_k+V^*A^{-1}UC$가 가역이라면 정리 10.3은 적용할 수 있다. 즉 $C^{-1}$을 사용하지 않는 형태를 선택할 수 있다.

### 10.6. 계수 1 갱신과 Sherman–Morrison 공식

$k=1$, $U=u$, $V=v$인 경우 $K=(1+v^*A^{-1}u)$는 스칼라다. 따라서

$$\boxed{\det(A+uv^*)=\det A(1+v^*A^{-1}u)}$$

이고 $1+v^*A^{-1}u\ne0$이면

$$\boxed{(A+uv^*)^{-1}=A^{-1}-\frac{A^{-1}uv^*A^{-1}}{1+v^*A^{-1}u}.}$$

이것이 Sherman–Morrison 공식이다. 분모가 0이면 행렬식 보조정리에 의해 갱신된 행렬은 특이하다. 예를 들어 $A=I_2$, $u=e_1$, $v=-e_1$이면 $A+uv^*=\text{diag}(0,1)$이고 분모가 0이다.

**예제 10.1.** $A=I_2$, $u=(1,2)^T$, $v=(2,0)^T$이면

$$A+uv^T=\begin{pmatrix}3&0\\4&1\end{pmatrix},\qquad1+v^Tu=3.$$

따라서 $\det(A+uv^T)=3$이고

$$ (A+uv^T)^{-1}=I_2-\frac13\begin{pmatrix}2&0\\4&0\end{pmatrix}=\begin{pmatrix}1/3&0\\-4/3&1\end{pmatrix}.$$

곱셈으로 검산하면 첫째와 둘째 대각성분은 1이고 비대각성분은 0이다.

**예제 10.2 (계수 2 갱신).**

$$A=\text{diag}(2,3,4),\qquad U=\begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix},\qquad V=\begin{pmatrix}1&1\\2&0\\0&1\end{pmatrix}.$$

먼저 $A^{-1}=\text{diag}(1/2,1/3,1/4)$이다. 보조행렬은

$$K=I_2+\begin{pmatrix}1&2&0\\1&0&1\end{pmatrix}\begin{pmatrix}1/2&0\\0&1/3\\1/4&1/4\end{pmatrix}=\begin{pmatrix}3/2&2/3\\3/4&5/4\end{pmatrix}.$$

$\det K=15/8-1/2=11/8$이다. 따라서

$$\det(A+UV^T)=24\cdot11/8=33.$$

직접 계산하면 $A+UV^T=\begin{pmatrix}3&2&0\\1&3&1\\2&2&5\end{pmatrix}$이다. 역행렬도 $2\times2$ 보조행렬의 역을 이용해 계산한다.

$$K^{-1}=\frac8{11}\begin{pmatrix}5/4&-2/3\\-3/4&3/2\end{pmatrix}.$$

이를 Woodbury 공식에 대입하여

$$ (A+UV^T)^{-1}=\frac1{33}\begin{pmatrix}13&-10&2\\-3&15&-3\\-4&-2&7\end{pmatrix}$$

를 얻는다. 갱신된 행렬과 역의 분자를 곱하면 $33I_3$이므로 검산된다. 실무에서 반복적인 공분산 갱신 또는 큰 행렬의 역 계산 시 이 관계가 유용하다. 다만 수치 계산에서는 역행렬을 명시적으로 구성하기보다 해당 보조 선형계의 해를 구하는 방식이 더 안정적일 수 있다.

### 10.7. 특이행렬에도 성립하는 계수 1 행렬식 갱신

**정리 10.5.** $A$의 가역성을 요구하지 않고도

$$\boxed{\det(A+uv^*)=\det A+v^*\text{adj}(A)u}$$

가 성립한다.

**증명.** $A$의 $j$번째 열을 $a_j$라 하면 갱신된 $j$번째 열은 $a_j+\bar v_j u$이다. 각 열에서 둘 중 하나를 선택하여 다중선형 전개한다. 두 개 이상의 열에서 $u$를 선택한 항은 두 열이 서로 비례하여 행렬식이 0이다. 따라서

$$\det(A+uv^*)=\det A+\sum_{j=1}^n\bar v_j\det A_j(u).$$

$j$번째 열로 여인수 전개하면 그 열을 삭제하는 모든 소행렬은 원래와 같으므로 $\det A_j(u)=\sum_i u_ic_{ij}$이다. 따라서 추가항은 $\sum_{j,i}\bar v_j c_{ij}u_i=v^*\text{adj}(A)u$이다. $\square$

가역이면 $\text{adj}A=(\det A)A^{-1}$을 대입하여 정리 10.2의 계수 1 버전을 얻는다. 이 다중선형 전개는 07장에서 행렬식의 미분을 유도할 때에도 사용한다.

## 11. 행렬의 직합, Hadamard 곱 및 Kronecker 곱

일반 행렬곱과 다른 연산들을 구별한다. 각 연산은 입력 크기, 출력 크기와 의미가 다르다.

| 연산 | 입력 | 출력 크기 | 정의 |
|---|---|---|---|
| 일반 행렬곱 $AB$ | $A:m\times n$, $B:n\times p$ | $m\times p$ | 행과 열을 곱한 후 합 |
| 직합 $A\oplus B$ | $A:m\times n$, $B:p\times q$ | $(m+p)\times(n+q)$ | 블록 대각 결합 |
| Hadamard 곱 $A\circ B$ | 동일 크기 $m\times n$ | $m\times n$ | 대응 성분의 곱 |
| Kronecker 곱 $A\otimes B$ | $A:m\times n$, $B:p\times q$ | $mp\times nq$ | 각 $a_{ij}$에 블록 $B$를 곱함 |

### 11.1. 직합 (direct sum)

**정의 11.1.** 두 행렬의 직합은

$$A\oplus B=\begin{pmatrix}A&0\\0&B\end{pmatrix}.$$

이는 외부 직합 공간에 각각 독립적으로 작용하는 선형사상 $(x,y)\mapsto(Ax,By)$의 표현이다. 01장의 벡터공간 직합과 연결된다. 각 입력의 차원과 출력의 차원은 다를 수 있다.

크기가 적합한 경우 다음이 성립한다.

$$\begin{aligned}
(A\oplus B)+(C\oplus D)&=(A+C)\oplus(B+D),\\
(A\oplus B)(C\oplus D)&=AC\oplus BD,\\
(A\oplus B)^*&=A^*\oplus B^*,\\
r(A\oplus B)&=r(A)+r(B).
\end{aligned}$$

첫 세 식은 블록행렬의 연산으로 직접 계산하고, 계수의 식은 두 출력 블록의 좌표가 서로 분리되어 열공간이 직합을 이루는 02장의 정리에서 성립한다. 정사각 블록에서는

$$\det(A\oplus B)=\det A\det B,\qquad\text{tr}(A\oplus B)=\text{tr}A+\text{tr}B.$$

가역 정사각 블록인 경우 $ (A\oplus B)^{-1}=A^{-1}\oplus B^{-1}$이다. 원래 행렬과 곱하면 각 블록에서 단위행렬을 얻기 때문이다. 여러 블록에 대해 $\bigoplus_{i=1}^k A_i=\text{diag}(A_1,\ldots,A_k)$로 확장한다.

**예제 11.1.** $A=(2)$, $B=\begin{pmatrix}1&3\\0&4\end{pmatrix}$이면

$$A\oplus B=\begin{pmatrix}2&0&0\\0&1&3\\0&0&4\end{pmatrix},\quad \det(A\oplus B)=2\cdot4=8,\quad\text{tr}(A\oplus B)=2+5=7.$$

두 블록은 서로 독립적으로 작용하므로 역행렬도 각각의 역행렬을 블록에 배치한다.

### 11.2. Hadamard 곱 (elementwise product)

**정의 11.2.** 같은 크기의 행렬 $A,B\in F^{m\times n}$에 대해

$$\boxed{(A\circ B)_{ij}=a_{ij}b_{ij}.}$$

예를 들어

$$\begin{pmatrix}1&2\\3&4\end{pmatrix}\circ\begin{pmatrix}5&6\\7&8\end{pmatrix}=\begin{pmatrix}5&12\\21&32\end{pmatrix}.$$

이는 일반 행렬곱 $\begin{pmatrix}19&22\\43&50\end{pmatrix}$와 다르다. 성분마다 스칼라 곱을 하므로 교환법칙, 결합법칙, 분배법칙이 성립한다. Hadamard 곱의 항등원은 단위행렬 $I$가 아니라 모든 성분이 1인 $J_{m\times n}$이다. 즉 $A\circ J=A$이지만 일반적으로 $A\circ I\ne A$이다.

**정리 11.1.** $r(A\circ B)\le r(A)r(B)$이다.

**증명.** 02장에서 계수분해로 $r(A)=r$, $r(B)=s$인 행렬을 각각 $A=\sum_{i=1}^r u_iv_i^T$, $B=\sum_{j=1}^s x_jy_j^T$로 쓸 수 있음을 증명하였다. 벡터의 성분별 곱도 $\circ$로 표기하면 각 성분의 직접 계산으로

$$ (u_iv_i^T)\circ(x_jy_j^T)=(u_i\circ x_j)(v_i\circ y_j)^T$$

이다. 따라서 $A\circ B=\sum_{i,j}(u_i\circ x_j)(v_i\circ y_j)^T$이며 각 항의 계수는 최대 1이다. 합의 계수 상계에 의해 전체 계수는 최대 $rs$이다. $\square$

계수의 곱은 상계일 뿐 일반적으로 등식은 아니다. 자기수반 양반정치행렬들의 Hadamard 곱도 양반정치라는 Schur 곱 정리는 06장의 Gram 행렬 이론과 연결된다. 이것은 행렬식의 Hadamard 부등식과 별개의 정리다.

**심화 연결 (Schur 곱 정리).** 06장의 양반정치행렬 분해 결과를 사용하면 $A=\sum_i u_i u_i^*$, $B=\sum_j v_jv_j^*$인 두 양반정치행렬에 대해

$$A\circ B=\sum_{i,j}(u_i\circ v_j)(u_i\circ v_j)^*$$

이다. 따라서 모든 벡터 $x$에 대해 $x^*(A\circ B)x=\sum_{i,j}|(u_i\circ v_j)^*x|^2\ge0$이다. 각 항은 자기수반이므로 $A\circ B$도 자기수반 양반정치다. 이 증명은 각 양반정치행렬이 벡터 외적의 합으로 표현된다는 06장의 정리를 전제로 한다.

### 11.3. Kronecker 곱의 성분별 정의

**정의 11.3.** $A\in F^{m\times n}$, $B\in F^{p\times q}$에 대해

$$A\otimes B=\begin{pmatrix}a_{11}B&\cdots&a_{1n}B\\\vdots&\ddots&\vdots\\a_{m1}B&\cdots&a_{mn}B\end{pmatrix}\in F^{mp\times nq}.$$

각 행·열의 인덱스를 원래의 두 인덱스 쌍으로 표현하면

$$\boxed{(A\otimes B)_{(i-1)p+k,(j-1)q+\ell}=a_{ij}b_{k\ell}}$$

이다. 이 공식은 각 블록이 차지하는 성분 위치를 정확히 지정한다.

**예제 11.2.** $A=\begin{pmatrix}1&2\\0&3\end{pmatrix}$, $B=\begin{pmatrix}0&1\\4&5\end{pmatrix}$이면

$$A\otimes B=\begin{pmatrix}B&2B\\0&3B\end{pmatrix}=\begin{pmatrix}0&1&0&2\\4&5&8&10\\0&0&0&3\\0&0&12&15\end{pmatrix}.$$

반면 $B\otimes A=\begin{pmatrix}0&A\\4A&5A\end{pmatrix}$이므로 둘은 같지 않다. Kronecker 곱은 일반적으로 비가환이다.

### 11.4. Kronecker 곱의 연산 법칙

**정리 11.2.** 크기가 호환되는 행렬들에 대해 다음이 성립한다.

$$\begin{aligned}
(A+C)\otimes B&=A\otimes B+C\otimes B,\\
A\otimes(B+D)&=A\otimes B+A\otimes D,\\
(cA)\otimes B&=c(A\otimes B)=A\otimes(cB),\\
(A\otimes B)^T&=A^T\otimes B^T,\\
(A\otimes B)^*&=A^*\otimes B^*,\\
(A\otimes B)(C\otimes D)&=(AC)\otimes(BD).
\end{aligned}$$

**증명.** 덧셈·스칼라배·전치는 정의의 성분별 표현에서 직접 확인된다. 혼합곱(mixed-product) 법칙을 자세히 보이자. $A\in F^{m\times n}$, $C\in F^{n\times r}$, $B\in F^{p\times q}$, $D\in F^{q\times s}$라 하면 $A\otimes B$의 크기는 $mp\times nq$, $C\otimes D$의 크기는 $nq\times rs$이다. 따라서 곱이 정의된다. 블록 $(i,j)$는

$$\sum_{k=1}^n(a_{ik}B)(c_{kj}D)=\left(\sum_{k=1}^n a_{ik}c_{kj}\right)BD=(AC)_{ij}BD$$

이므로 오른쪽 Kronecker 곱의 해당 블록과 같다. $\square$

결합법칙 $(A\otimes B)\otimes C=A\otimes(B\otimes C)$도 인덱스를 사전식 순서로 일관되게 배열하면 각 성분이 $a_{ij}b_{k\ell}c_{rs}$인 동일한 행렬이 됨을 확인하여 성립한다.

**따름정리 11.1.** $A,B$가 가역 정사각이면

$$(A\otimes B)^{-1}=A^{-1}\otimes B^{-1}.$$

이는 혼합곱 법칙에 의해 $(A\otimes B)(A^{-1}\otimes B^{-1})=I_m\otimes I_p=I_{mp}$이며 반대 순서도 성립하기 때문이다. 반대로 둘 중 하나라도 특이면 02장의 Kronecker 계수 공식에서 전체도 특이다.

### 11.5. Kronecker 곱의 계수, 대각합, 행렬식

02장에서 계수 표준형을 이용하여 $r(A\otimes B)=r(A)r(B)$를 증명하였다. 일반 행렬곱 및 Hadamard 곱에 대한 계수 공식과 구별한다.

**정리 11.3.** $A\in F^{m\times m}$, $B\in F^{n\times n}$이면

$$\boxed{\text{tr}(A\otimes B)=\text{tr}A\text{tr}B,\qquad\det(A\otimes B)=(\det A)^n(\det B)^m.}$$

**증명.** 대각 블록들은 $a_{ii}B$이므로 대각합은

$$\sum_{i=1}^m a_{ii}\text{tr}B=(\text{tr}A)(\text{tr}B)$$

이다.

행렬식은 고윳값이나 삼각화를 가정하지 않고 증명할 수 있다. 혼합곱 법칙으로

$$A\otimes B=(A\otimes I_n)(I_m\otimes B).$$

두 번째 인수 $I_m\otimes B=B\oplus\cdots\oplus B$에는 $B$가 $m$개 있으므로 행렬식은 $(\det B)^m$이다.

첫 번째 인수의 행·열 인덱스는 $(i,k)$의 사전식 순서다. 같은 치환을 행과 열에 적용하여 순서를 $(k,i)$로 바꾸면 성분 $a_{ij}\delta_{k\ell}$은 $\delta_{k\ell}a_{ij}$로 재배열되어 $I_n\otimes A$의 성분이 된다. 따라서 어떤 순열행렬 $P$에 대해 $P(A\otimes I_n)P^{-1}=I_n\otimes A$이다. 닮음 불변성과 직합의 행렬식에 의해 $\det(A\otimes I_n)=(\det A)^n$이다. 그러므로 곱의 행렬식 정리에서 원하는 식을 얻는다. 이 증명은 특이행렬에도 적용된다. $\square$

**예제 11.3.** $A=\text{diag}(2,3)$, $B=\begin{pmatrix}1&1\\0&4\end{pmatrix}$이면

$$A\otimes B=2B\oplus3B=\begin{pmatrix}2&2&0&0\\0&8&0&0\\0&0&3&3\\0&0&0&12\end{pmatrix}.$$

대각합은 $2+8+3+12=25=(2+3)(1+4)$이다. 행렬식은 $2\cdot8\cdot3\cdot12=576=6^2\cdot4^2$이다.

### 11.6. 블록 결합과 순서에 관한 주의점

대각행렬 $D=\text{diag}(d_1,\ldots,d_k)$에 대해 $D\otimes A=d_1A\oplus\cdots\oplus d_kA$이다. 정의에서 비대각 블록이 모두 0임을 확인할 수 있다. 행벡터 $x^T$와 열벡터 $y$의 Kronecker 곱은 $x^T\otimes y=[x_1y\ \cdots\ x_ny]=yx^T$이며, 바깥곱과 연결된다.

수평 블록 결합 $[A_1\ A_2]$와 $B$의 Kronecker 곱은 블록 열 순서에 따라

$$[A_1\ A_2]\otimes B=[A_1\otimes B\quad A_2\otimes B]$$

이다. 반면 $A\otimes[B_1\ B_2]$와 $[A\otimes B_1\quad A\otimes B_2]$는 일반적으로 열 순서가 다르다.

**반례 11.1.** $A=I_2$, $B_1=(1)$, $B_2=(2)$이면

$$A\otimes[B_1\ B_2]=\begin{pmatrix}1&2&0&0\\0&0&1&2\end{pmatrix},$$

$$[A\otimes B_1\quad A\otimes B_2]=\begin{pmatrix}1&0&2&0\\0&1&0&2\end{pmatrix}.$$

두 번째 행렬은 첫 번째 행렬의 열을 $(1,3,2,4)$ 순으로 재배열한 것이다. 따라서 행렬 자체의 등식은 성립하지 않지만 치환행렬로 연결된다. 이러한 순서의 변환을 07장의 벡터화 및 교환행렬에서 일반적으로 다룬다.

> 치환행렬: 1이 어느 행에도 하나씩, 어느 열에도 하나씩, 나머지는 모두 0인 정방행렬. 이 행렬은 벡터 성분 순서를 다시 배열한다.

## 12. 연습문제

**1.** 행렬식의 각 열에 대한 선형성과 행렬 전체에 대한 비선형성을 구별하여 설명하고 반례를 제시하라.

**2.** Woodbury 항등식을 직접 곱하여 증명하고 필요한 가역성 조건을 명시하라.

**3.** 가역 정사각행렬 $A,B$에 대해 $(AB)^{-1}=B^{-1}A^{-1}$을 증명하라.

**4.** $A=\begin{pmatrix}2&1\\1&3\end{pmatrix}$의 여인수행렬, 수반행렬, 역행렬을 구하라.

**5.** 정사각 가역행렬 $A$에 대해 $\det(A^{-1})=1/\det(A)$임을 증명하라.

**6.** 크래머 공식으로 다음 연립방정식을 풀어라.

$$\text{(1)}\ \begin{cases}5x+3y=2\\4x-y=5\end{cases}\qquad\text{(2)}\ \begin{cases}x-2y+3z=8\\2x+4y-3z=6\\3x+4y+6z=30\end{cases}$$

**7.** $\sigma=(4,1,3,2)$의 역전 수, 부호, 역순열의 부호를 구하라. 이 순열을 Leibniz 전개의 한 항에 대응시켰을 때 어떤 성분을 곱하는지 적어라.

**8.** 다음 $4\times4$ 행렬의 행렬식을 기본 행연산과 대각곱으로 계산하고 소행렬식 전개로 검산하라.

$$A=\begin{pmatrix}1&2&0&1\\0&1&3&2\\2&4&1&3\\1&0&2&1\end{pmatrix}.$$

**9.** $A=\begin{pmatrix}1&2&3\\2&4&6\\0&1&1\end{pmatrix}$의 계수를 소행렬식으로 판정하고 $\text{adj}A$와 그 계수를 구하라.

**10.** $X=\begin{pmatrix}1&2\\0&1\\2&0\end{pmatrix}$에 대해 $\det(X^TX)$를 직접 계산한 후 Cauchy–Binet 정리로 검산하라.

**11.** $A=\begin{pmatrix}2&1\\3&4\end{pmatrix}$에서 $\det(tI+A)$를 직접 계산하고 그 계수가 주소행렬식의 합과 일치하는지 확인하라.

**12.** $t_1=-1,t_2=0,t_3=2$인 Vandermonde 행렬의 행렬식을 구하고, 점 $(-1,2),(0,1),(2,7)$을 지나는 차수 2 이하 다항식을 구하라.

**13.** $A=\begin{pmatrix}1&2&0\\0&1&3\end{pmatrix}$, $B=\begin{pmatrix}2&1\\1&0\\-1&2\end{pmatrix}$에 대해 $AB$, $BA$와 두 대각합을 구하여 순환성을 확인하라.

**14.** $M=\begin{pmatrix}2&3\\1&4\end{pmatrix}$의 각 원소를 하나의 스칼라 블록으로 생각하고, $A=2$ 및 $D=4$를 피벗으로 선택한 두 Schur 보완을 각각 구하라. 행렬식과 역행렬을 두 방법으로 구하여 비교하라.

**15.** $A=\text{diag}(2,3)$, $u=v=(1,1)^T$, $C=(2)$에 대해 $A+uCv^T$의 행렬식과 역행렬을 일반형 Woodbury 공식으로 계산하라.

**16.** $A=\text{diag}(2,0)$에서 $u=e_2,v=e_2$로 갱신한다. 원래 $A$가 특이한데도 갱신된 행렬이 가역임을 보이고, 수반행렬을 이용하여 행렬식을 계산하라.

**17.** $A=\begin{pmatrix}1&2\\2&4\end{pmatrix}$, $B=\begin{pmatrix}1&3\\3&9\end{pmatrix}$에 대해 일반 곱, Hadamard 곱, Kronecker 곱 각각의 계수를 구하라. 계수 공식이 어떻게 다른지 설명하라.

**18.** $A=\begin{pmatrix}2&1\\0&3\end{pmatrix}$, $B=\begin{pmatrix}1&2\\0&4\end{pmatrix}$에 대해 $A\otimes B$를 구하고 행렬식·대각합을 직접 계산하여 일반 공식과 비교하라.

## 13. 연습문제 상세 풀이

### 문제 1. 다중선형성과 전체 선형성

행렬식에서 한 열만 변화시키고 나머지를 고정하면

$$\det[a_1\ \cdots\ (cu+dv)\ \cdots\ a_n]=c\det[a_1\ \cdots\ u\ \cdots\ a_n]+d\det[a_1\ \cdots\ v\ \cdots\ a_n]$$

이다. 이는 다중선형성이다. 그러나 $A+B$에서는 일반적으로 모든 열이 동시에 바뀐다. 예를 들어 $A=B=I_2$이면

$$\det(A+B)=\det(2I_2)=4,\qquad\det A+\det B=2.$$

따라서 두 값이 같지 않다. 반대로 $[e_1+e_2\ e_2]$처럼 첫 번째 열만 바꾸면 $\det[e_1+e_2\ e_2]=\det[e_1\ e_2]+\det[e_2\ e_2]=1+0=1$로 선형성이 성립한다.

### 문제 2. Woodbury 항등식

$A\in F^{n\times n}$가 가역이며 $U,V\in F^{n\times k}$라고 하자. $K=I_k+V^*A^{-1}U$가 가역이라고 추가로 가정한다. 후보 역행렬을 $G=A^{-1}-A^{-1}UK^{-1}V^*A^{-1}$로 두면

$$\begin{aligned}(A+UV^*)G&=I-UK^{-1}V^*A^{-1}+UV^*A^{-1}-UV^*A^{-1}UK^{-1}V^*A^{-1}\\&=I+U[V^*A^{-1}-(I+V^*A^{-1}U)K^{-1}V^*A^{-1}]\\&=I+U[V^*A^{-1}-KK^{-1}V^*A^{-1}]=I.\end{aligned}$$

따라서 $G$는 역행렬이다. 행렬식 보조정리에 의해 $A$가 가역일 때 $\det(A+UV^*)=\det A\det K$이므로 $K$의 가역성은 갱신 행렬의 가역성과 동치다. 두 가역조건이 바로 공식이 정의되는 조건이다.

### 문제 3. 곱의 역행렬

$$ (AB)(B^{-1}A^{-1})=A(BB^{-1})A^{-1}=I,$$
$$ (B^{-1}A^{-1})(AB)=B^{-1}(A^{-1}A)B=I.$$

따라서 $B^{-1}A^{-1}$는 $AB$의 양쪽 역행렬이다. 역행렬의 유일성으로 $(AB)^{-1}=B^{-1}A^{-1}$을 얻는다. 행렬의 곱셈에는 일반적으로 교환법칙이 성립하지 않으므로 순서를 바꾸어야 한다.

### 문제 4. 역행렬 계산

$$A=\begin{pmatrix}2&1\\1&3\end{pmatrix},\qquad \det A=2(3)-1(1)=5.$$

여인수는 $c_{11}=3,c_{12}=-1,c_{21}=-1,c_{22}=2$이다. 따라서 여인수행렬과 고전적 수반행렬은 우연히 대칭이므로 모두 $\begin{pmatrix}3&-1\\-1&2\end{pmatrix}$이다.

$$\boxed{A^{-1}=\frac15\begin{pmatrix}3&-1\\-1&2\end{pmatrix}.}$$

직접 검산하면 $AA^{-1}=\frac15\begin{pmatrix}5&0\\0&5\end{pmatrix}=I_2$이다.

### 문제 5. 역행렬의 행렬식

$A$가 가역이므로 $AA^{-1}=I_n$이며 곱의 행렬식 정리에 의해

$$\det A\det(A^{-1})=\det I_n=1.$$

$\det A\ne0$이므로 양변을 $\det A$로 나누면 $\det(A^{-1})=1/\det A$이다.

### 문제 6. 크래머 공식

**(1)**

$$A=\begin{pmatrix}5&3\\4&-1\end{pmatrix},\quad b=(2,5)^T.$$

$$\det A=-5-12=-17,\quad\det A_1=\begin{vmatrix}2&3\\5&-1\end{vmatrix}=-17,\quad\det A_2=\begin{vmatrix}5&2\\4&5\end{vmatrix}=17.$$

따라서 $x=1,y=-1$이다. 검산하면 $5-3=2$, $4+1=5$이다.

**(2)**

$$A=\begin{pmatrix}1&-2&3\\2&4&-3\\3&4&6\end{pmatrix},\qquad b=(8,6,30)^T.$$

첫째 행으로 여인수 전개하면

$$\det A=1(24+12)+2(12+9)+3(8-12)=66.$$

각 열을 차례로 $b$로 치환한다.

$$\begin{aligned}
\det A_1&=\begin{vmatrix}8&-2&3\\6&4&-3\\30&4&6\end{vmatrix}=8(36)+2(126)+3(-96)=252,\\
\det A_2&=\begin{vmatrix}1&8&3\\2&6&-3\\3&30&6\end{vmatrix}=1(126)-8(21)+3(42)=84,\\
\det A_3&=\begin{vmatrix}1&-2&8\\2&4&6\\3&4&30\end{vmatrix}=1(96)+2(42)+8(-4)=148.
\end{aligned}$$

따라서

$$\boxed{(x,y,z)=\left(\frac{252}{66},\frac{84}{66},\frac{148}{66}\right)=\left(\frac{42}{11},\frac{14}{11},\frac{74}{33}\right).}$$

세 식에 대입하면 각각 $8,6,30$이 나온다. $\det A$가 비영이므로 유일해다.

### 문제 7. 순열의 부호

$\sigma=(4,1,3,2)$의 역전은 위치 쌍 $(1,2),(1,3),(1,4),(3,4)$ 네 개다. 따라서 $\text{inv}\sigma=4$, $\text{sgn}\sigma=+1$이다. 역순열은 $(2,4,3,1)$이고 역전이 네 개이므로 부호 역시 +1이다. 해당 순열이 선택하는 항은

$$+a_{14}a_{21}a_{33}a_{42}$$

이다. 각 행에서 하나씩 선택하고 열 인덱스도 모두 다르다.

### 문제 8. 4차 행렬식

$$\begin{aligned}
A&=\begin{pmatrix}1&2&0&1\\0&1&3&2\\2&4&1&3\\1&0&2&1\end{pmatrix}\\
&\xrightarrow{R_3-2R_1,\ R_4-R_1}\begin{pmatrix}1&2&0&1\\0&1&3&2\\0&0&1&1\\0&-2&2&0\end{pmatrix}\\
&\xrightarrow{R_4+2R_2}\begin{pmatrix}1&2&0&1\\0&1&3&2\\0&0&1&1\\0&0&8&4\end{pmatrix}\\
&\xrightarrow{R_4-8R_3}\begin{pmatrix}1&2&0&1\\0&1&3&2\\0&0&1&1\\0&0&0&-4\end{pmatrix}.
\end{aligned}$$

행의 배수를 다른 행에 더하거나 빼는 연산만 사용하였으므로 행렬식은 불변이다. 대각곱은 $1\cdot1\cdot1\cdot(-4)=-4$이다. 검산을 위해 첫 단계 행연산을 적용한 행렬의 첫 열로 전개하면

$$\det A=\begin{vmatrix}1&3&2\\0&1&1\\-2&2&0\end{vmatrix}=1(0-2)-3(0+2)+2(0+2)=-4$$

로 일치한다.

### 문제 9. 계수와 수반행렬

둘째 행이 첫째 행의 2배이므로 $\det A=0$이고 계수는 최대 2이다. 첫째·셋째 행과 첫째·둘째 열로 이루어진 소행렬식은

$$\det A[\{1,3\},\{1,2\}]=\begin{vmatrix}1&2\\0&1\end{vmatrix}=1\ne0$$

이다. 따라서 $r(A)=2$이다. 여인수행렬은 각 삭제 소행렬식을 계산하면

$$C=\begin{pmatrix}-2&-2&2\\1&1&-1\\0&0&0\end{pmatrix}$$

이며, 예를 들어 $c_{11}=4\cdot1-6\cdot1=-2$, $c_{21}=-\det\begin{pmatrix}2&3\\1&1\end{pmatrix}=1$이다. 그 전치

$$\text{adj}A=\begin{pmatrix}-2&1&0\\-2&1&0\\2&-1&0\end{pmatrix}$$

는 비영행렬이고 첫째 열이 둘째 열의 -2배, 셋째 열은 0이므로 계수가 1이다. $A\text{adj}A=0$도 직접 확인할 수 있다. 이는 $r(A)=n-1$인 경우 수반행렬의 계수가 1이라는 정리와 일치한다.

### 문제 10. Cauchy–Binet과 Gram 행렬

$$X^TX=\begin{pmatrix}5&2\\2&5\end{pmatrix}$$

이므로 행렬식은 $25-4=21$이다. 모든 두 행 인덱스 조합에 대한 2차 소행렬식은

$$\det X[\{1,2\},:]=1,\quad\det X[\{1,3\},:]=-4,\quad\det X[\{2,3\},:]=-2$$

이다. Cauchy–Binet의 Gram 형태를 적용하면 $1^2+(-4)^2+(-2)^2=21$이다. 두 계산이 일치하며 값이 양수이므로 $X$는 최대 열계수를 갖는다.

### 문제 11. 주소행렬식과 다항식 계수

$$\det(tI_2+A)=\begin{vmatrix}t+2&1\\3&t+4\end{vmatrix}=(t+2)(t+4)-3=t^2+6t+5.$$

0차 주소행렬식의 합은 빈 행렬의 행렬식 1이다. 1차 주소행렬식의 합은 $2+4=6=\text{tr}A$이고 2차 주소행렬식은 $\det A=8-3=5$이다. 따라서 모든 계수가 정리 3.3과 일치한다.

### 문제 12. Vandermonde 행렬과 다항식 보간

$$V=\begin{pmatrix}1&-1&1\\1&0&0\\1&2&4\end{pmatrix},\qquad\det V=(0-(-1))(2-(-1))(2-0)=6.$$

$p(t)=a+bt+ct^2$라 하면 $V(a,b,c)^T=(2,1,7)^T$이다. 우변은 각각 세 점의 함숫값이다. 이를 식으로 쓰면

$$a-b+c=2,\quad a=1,\quad a+2b+4c=7.$$

따라서 $-b+c=1$, $b+2c=3$이다. 첫 번째 식에서 $c=b+1$을 대입하면 $3b+2=3$으로 $b=1/3$, $c=4/3$이다. 그러므로

$$\boxed{p(t)=1+\frac13t+\frac43t^2.}$$

$p(-1)=2,p(0)=1,p(2)=7$로 확인된다. $\det V\ne0$이므로 이 다항식은 유일하다.

### 문제 13. 직사각행렬과 대각합의 순환성

$$AB=\begin{pmatrix}4&1\\-2&6\end{pmatrix},\qquad BA=\begin{pmatrix}2&5&3\\1&2&0\\-1&0&6\end{pmatrix}.$$

첫 번째 행렬은 $2\times2$, 두 번째는 $3\times3$이다. 대각합은 각각 $4+6=10$, $2+2+6=10$이다. 따라서 서로 크기도 다르고 행렬 자체도 같지 않지만 대각합은 같다. 이것이 $\text{tr}(AB)=\text{tr}(BA)$의 의미다.

### 문제 14. 두 Schur 보완

$A=2,B=3,C=1,D=4$로 두면

$$S_A=4-1\cdot\frac12\cdot3=\frac52,\qquad S_D=2-3\cdot\frac14\cdot1=\frac54.$$

따라서 두 행렬식 공식은 $\det M=2\cdot5/2=4\cdot5/4=5$로 일치한다.

$A$를 피벗으로 한 공식에 대입하면

$$M^{-1}=\begin{pmatrix}\frac12+\frac12\cdot3\cdot\frac25\cdot1\cdot\frac12&-\frac12\cdot3\cdot\frac25\\-\frac25\cdot1\cdot\frac12&\frac25\end{pmatrix}=\frac15\begin{pmatrix}4&-3\\-1&2\end{pmatrix}.$$

$D$를 피벗으로 하면

$$M^{-1}=\begin{pmatrix}\frac45&-\frac45\cdot3\cdot\frac14\\-\frac14\cdot1\cdot\frac45&\frac14+\frac14\cdot1\cdot\frac45\cdot3\cdot\frac14\end{pmatrix}=\frac15\begin{pmatrix}4&-3\\-1&2\end{pmatrix}.$$

두 공식은 같은 역행렬을 제공한다. 직접 곱하면 $MM^{-1}=I_2$이다.

### 문제 15. 가중 저계수 갱신

$A^{-1}=\text{diag}(1/2,1/3)$이고 $C^{-1}=1/2$이다. 따라서

$$H=C^{-1}+v^TA^{-1}u=\frac12+\frac12+\frac13=\frac43.$$

가중 행렬식 보조정리에 따라 $\det(A+uCv^T)=6\cdot2\cdot4/3=16$이다. 일반형 Woodbury 공식에서

$$\begin{aligned}(A+uCv^T)^{-1}&=\begin{pmatrix}1/2&0\\0&1/3\end{pmatrix}-\begin{pmatrix}1/2\\1/3\end{pmatrix}\frac34\begin{pmatrix}1/2&1/3\end{pmatrix}\\&=\begin{pmatrix}1/2&0\\0&1/3\end{pmatrix}-\begin{pmatrix}3/16&1/8\\1/8&1/12\end{pmatrix}\\&=\frac1{16}\begin{pmatrix}5&-2\\-2&4\end{pmatrix}.\end{aligned}$$

직접 $A+uCv^T=\begin{pmatrix}4&2\\2&5\end{pmatrix}$이므로 행렬식 $20-4=16$과 역행렬 공식으로도 같은 결과를 얻는다.

### 문제 16. 특이행렬의 계수 1 갱신

$$A=\begin{pmatrix}2&0\\0&0\end{pmatrix},\quad uv^T=\begin{pmatrix}0&0\\0&1\end{pmatrix},\quad A+uv^T=\begin{pmatrix}2&0\\0&1\end{pmatrix}.$$

원래 $A$는 행렬식이 0이므로 일반적인 $A^{-1}$을 사용하는 행렬식 보조정리를 적용할 수 없다. 그러나 $\text{adj}A=\begin{pmatrix}0&0\\0&2\end{pmatrix}$이므로 정리 10.5에서

$$\det(A+uv^T)=0+e_2^T\text{adj}(A)e_2=2.$$

직접 계산한 행렬식도 2이다. 따라서 갱신된 행렬은 가역이다. 이는 원래 행렬의 가역성과 갱신 후 가역성이 반드시 같은 것은 아니라는 예다.

### 문제 17. 세 가지 곱의 계수

$A=(1,2)^T(1\ \ 2)$, $B=(1,3)^T(1\ \ 3)$로 각각 계수 1이다. 일반 행렬곱은

$$AB=\begin{pmatrix}7&21\\14&42\end{pmatrix}=7(1,2)^T(1\ \ 3)$$

이므로 계수 1이다. Hadamard 곱은

$$A\circ B=\begin{pmatrix}1&6\\6&36\end{pmatrix}=(1,6)^T(1\ \ 6)$$

이므로 계수 1이다. Kronecker 곱은 02장의 정확식에 의해 계수 $r(A)r(B)=1$이다. 여기서는 세 계수가 우연히 같지만 일반적인 결과는 다르다.

$$r(AB)\le\min(r(A),r(B)),\quad r(A\circ B)\le r(A)r(B),\quad r(A\otimes B)=r(A)r(B).$$

예를 들어 $A=B=I_2$이면 일반 곱과 Hadamard 곱의 계수는 2이지만 Kronecker 곱의 계수는 4이다.

### 문제 18. Kronecker 곱의 행렬식 및 대각합

$$A\otimes B=\begin{pmatrix}2B&B\\0&3B\end{pmatrix}=\begin{pmatrix}2&4&1&2\\0&8&0&4\\0&0&3&6\\0&0&0&12\end{pmatrix}.$$

상삼각이므로 행렬식은 $2\cdot8\cdot3\cdot12=576$이고 대각합은 $2+8+3+12=25$이다. 원래 두 행렬의 행렬식은 6, 4이므로 $(\det A)^2(\det B)^2=6^2\cdot4^2=576$이다. 대각합은 각각 5, 5이므로 곱은 25이다. 두 일반 공식과 일치한다.

## 14. 기존 내용과 후속 장의 연결

| 기존 03 내용 | 개정된 위치 |
|---|---|
| 순열과 행렬식, 교대 다중선형성, 기본 법칙 | 1–2절에서 정의·존재성·유일성부터 엄밀하게 전개 |
| 소행렬식과 여인수, 라플라스 전개 | 3절에서 기호 구분 및 일반화 전개 증명 |
| Cauchy–Binet 정리 | 4절 신설, Gram 행렬식 및 계수의 소행렬식 판정 추가 |
| 역행렬·수반행렬·크래머 공식 | 5절, 특이행렬의 수반행렬과 계수에 관한 정리 추가 |
| Vandermonde 행렬식·특수 행렬식 | 6절, 열 소거에 의한 귀납 증명 |
| 대각합과 순환성 | 7절, 성분별 증명과 Frobenius 내적 |
| 블록행렬, Schur 보완 | 8–9절, 행렬식뿐 아니라 계수·가역성·두 역행렬 공식 증명 |
| 저계수 갱신, Woodbury 및 Sherman–Morrison | 10절, 일반 가중형 및 특이행렬의 계수 1 갱신 추가 |
| 직합·Hadamard 곱·Kronecker 곱 | 11절, 각 곱의 성분과 크기·계수 구분 |
| 기존 연습문제 | 12–13절 문제 1–6에 보존 및 상세 풀이 추가 |

이 장에서 정의한 행렬식과 대각합의 닮음 불변성은 05장의 스펙트럼 이론을 이해하는 출발점이다. 주소행렬식·Schur 보완·Gram 행렬식은 06장의 양정치성과 행렬분해 판정에 사용된다. 07장에서는 행렬식의 미분 및 Kronecker 곱을 활용한 벡터화로 나아가고, 08장에서는 Schur 보완과 대각합 항등식의 통계적 의미를 다룬다. 00–02번에서 이미 증명한 일반 행렬 연산과 계수 결과는 반복적으로 정의하지 않고 필요한 위치에 연결하였다.

## 참고문헌

1. Sheldon Axler (2024), *Linear Algebra Done Right*, 4th ed., Springer, Chapter 9 (Multilinear Algebra and Determinants). [공개 교재](https://linear.axler.net/), [DOI](https://doi.org/10.1007/978-3-031-41026-0). 교대 다중선형성에 기반한 행렬식, 존재성·유일성 및 곱셈법칙.
2. Gilbert Strang, MIT OpenCourseWare, *18.06 Linear Algebra*, [Lecture 18: Properties of determinants](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-18-properties-of-determinants/), [Lecture 19: Determinant formulas and cofactors](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-19-determinant-formulas-and-cofactors/). 소거법, 여인수와 행렬식의 계산.
3. H. C. Pinkham, *Linear Algebra*, §11.8 The Cauchy–Binet Theorem. [Columbia University 교재](https://www.math.columbia.edu/department/pinkham/HCP_LinearAlgebra.pdf). 직사각행렬 곱의 소행렬식 전개.
4. Stephen Boyd and Lieven Vandenberghe (2004), *Convex Optimization*, Appendix A.5.5 Schur complement. [공개 교재](https://web.stanford.edu/~boyd/cvxbook/). 블록 소거, Schur 보완 및 양정치성의 연결.
5. Kaare Brandt Petersen and Michael Syskind Pedersen (2012), *The Matrix Cookbook*. [DTU 공개 자료](https://www2.imm.dtu.dk/pubdb/pubs/3274-full.html). 행렬식·역행렬·대각합 및 저계수 갱신·Kronecker 곱의 항등식.
