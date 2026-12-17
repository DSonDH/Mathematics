# 06. 정부호성, 행렬분해와 일반화역행렬

04에서는 직교분해와 최소제곱을, 05에서는 자기수반행렬의 스펙트럼 분해를 다루었다. 이 장에서는 이차형식의 부호를 판정하고, 삼각분해와 특잇값 분해를 이용해 선형계·최소제곱·저계수 근사 문제를 푼다.

$F=\mathbb R$ 또는 $\mathbb C$이고, 벡터는 열벡터다. $A^*=\overline A^{\,T}$이며 표준내적은 $\langle u,v\rangle=u^*v$이다. 벡터 노름 $\|x\|$는 이 내적이 유도하는 노름이다. $r(A)$는 계수, $\text{im}A$는 열공간이다. 복소 행렬에서 행공간에 대응하는 열벡터 공간은 $\text{im}A^*$로 표시한다.

이 장에서 분해를 고를 때에는 다음 조건을 먼저 확인한다.

| 문제 | 분해와 핵심 조건 | 계산할 식 |
|---|---|---|
| 가역 정사각 선형계 | 행 교환을 포함한 $PA=LU$ | $Lz=Pb$, $Ux=z$ |
| 양의 정부호 선형계 | $A=LL^*$ | $Lz=b$, $L^*x=z$ |
| 열이 독립인 최소제곱 | 축소 QR $A=QR$ | $Rx=Q^*b$ |
| 계수 부족을 허용하는 최소제곱 | compact SVD | $A^+b$로 최소노름해 계산 |
| 계수 제한이 있는 근사 | 절단 SVD | $\sum_{i=1}^k\sigma_i u_iv_i^*$ |

04 §4.6은 최소제곱의 존재와 해집합을 정사영으로 설명한다. 이 장은 이미 구한 분해를 이용해 해를 계산하고 입력의 작은 변화가 결과에 미치는 영향을 분석한다. 05의 스펙트럼 정리는 여기서 제곱근·SVD의 출발점이며, 07의 최적화와 08의 GLS·PCA는 그 응용이다.

## 6.1. 이차형식과 정부호 판정

### 6.1.1. 형식, 고윳값과 Gram 행렬

$u^TAv$는 두 인수 각각에 선형인 **쌍선형형식**이다. 복소수에서 $h(u,v)=u^*Av$는 첫째 인수에 켤레선형이고 둘째 인수에 선형인 **반쌍선형형식**이다. 예를 들어 $h(au,bv)=\bar a b\,h(u,v)$이다. $A=A^*$이면 $h(v,u)=\overline{h(u,v)}$이므로 $q_A(x)=h(x,x)=x^*Ax$는 실수다. 실수의 임의의 정사각행렬 $M$에 대해서는 스칼라 $x^TMx$를 전치하여

$$x^TMx=x^TM^Tx=x^T\frac{M+M^T}{2}x$$

를 얻는다. 이 장의 정부호성은 자기수반행렬에 대해 정의한다.

**행렬이 정하는 이차형식.** $A\in F^{n\times n}$이라 하자. 행렬 $A$를 고정하고, 두 벡터 $u,v\in F^n$에 대해 $h_A(u,v)=u^*Av$로 둔다. 두 입력에 같은 벡터 $x$를 넣어 얻는 함수가 $A$가 정하는 이차형식 $q_A$이다.

$$
q_A(x):=h_A(x,x)=x^*Ax,\qquad x\in F^n.
$$

먼저 $Ax$를 계산하면 열벡터가 나오고, 왼쪽에서 행벡터 $x^*$를 곱하면 스칼라가 나온다. $A=A^*$이면 $\overline{x^*Ax}=x^*A^*x=x^*Ax$이므로 그 스칼라는 실수다. 따라서 자기수반행렬 $A$에 대해서는 $q_A:F^n\to\mathbb R$로 쓸 수 있다.

예를 들어 $A=\text{diag}(2,3)$이고 $x=(x_1,x_2)^T$이면 $q_A(x)=2|x_1|^2+3|x_2|^2$이다. $x\ne0$이면 적어도 한 좌표가 비영이므로 $q_A(x)>0$이다. 따라서 이 행렬 $A$는 양의 정부호다.

**정의 6.1 (정부호성).** 자기수반행렬 $A=A^*$의 정부호성은 함수 $q_A(x)=x^*Ax$의 부호로 다음과 같이 정한다.

- 모든 $x\ne0$에 대해 $q_A(x)>0$이면 $A$는 **양의 정부호(positive definite)** 이며 $A\succ0$으로 쓴다.
- 모든 $x\in F^n$에 대해 $q_A(x)\ge0$이면 $A$는 **양의 준정부호(positive semidefinite)** 이며 $A\succeq0$으로 쓴다.
- $-A$가 양의 정부호 또는 양의 준정부호이면 $A$는 각각 **음의 정부호(negative definite)** 또는 **음의 준정부호(negative semidefinite)** 다.
- $q_A(u)>0$인 벡터 $u$와 $q_A(v)<0$인 벡터 $v$가 모두 존재하면 $A$는 **부정치(indeterminate)** 다.

**정리 6.1.** $A\succ0$일 필요충분조건은 모든 고윳값이 양수인 것이다. $A\succeq0$일 필요충분조건은 모든 고윳값이 음이 아닌 것이다.

**증명.** 05의 스펙트럼 정리에 의해 $A=Q\text{diag}(\lambda_i)Q^*$이다. $z=Q^*x$로 두면

$$q_A(x)=\sum_i\lambda_i|z_i|^2.$$

$Q^*$가 가역이므로 $x\ne0$이면 $z$의 적어도 한 좌표가 비영이다. 따라서 모든 $\lambda_i>0$이면 합이 양수이고, 모든 $\lambda_i\ge0$이면 합이 음이 아니다. 역으로 $x=Qe_i$를 대입하면 $q_A(x)=\lambda_i$이므로 각 부호 조건이 필요하다. $\square$

따라서 $A\succeq0$ 안에서 가역성은 $A\succ0$과 동치다. 가역행렬 전체에서는 예를 들어 $-I$도 가역이다. $A\succ0$이면 $a_{ii}=q_A(e_i)>0$이고 $A^{-1}\succ0$이다. 역행렬의 고윳값이 $1/\lambda_i$이기 때문이다. 같은 크기의 양의 정부호행렬끼리 또는 양의 준정부호행렬끼리 더하면 해당 성질이 유지된다. 이는 두 이차형식 값을 더하면 확인된다.

**정리 6.2 (Gram 행렬).** $X=[x_1\ \cdots\ x_p]\in F^{n\times p}$에 대해 $X^*X=(\langle x_i,x_j\rangle)_{ij}$이고 $X^*X\succeq0$이다. 또한

$$
\begin{aligned}
\ker(X^*X)&=\ker X, & r(X^*X)&=r(X),\\
\ker(XX^*)&=\ker X^*, & r(XX^*)&=r(X).
\end{aligned}
$$

따라서 $X^*X\succ0$은 최대 열계수 $r(X)=p$와 동치이고, $XX^*\succ0$은 최대 행계수 $r(X)=n$과 동치다.

**증명.** $z^*X^*Xz=\|Xz\|^2$이다. $Xz=0$이면 $X^*Xz=0$이고, $X^*Xz=0$이면 위 식으로 $\|Xz\|^2=0$이어서 $Xz=0$이다. 두 핵의 정의역이 $F^p$이므로 차원정리로 첫째 줄을 얻는다. $X^*$에 같은 논리를 적용하면 둘째 줄이 나오며, $r(X^*)=r(X)$를 쓴다. 정부호 조건은 이차형식이 영이 되는 비영벡터가 없는 조건이다. $\square$

$XX^*$는 $X^*$의 열들에 대한 Gram 행렬이다. 예를 들어 $X=(1,2)^T$이면 $X^*X=(5)\succ0$이고 $XX^*=\begin{pmatrix}1&2\\2&4\end{pmatrix}$는 $(-2,1)^T$를 영벡터로 보낸다. 두 Gram 행렬의 대각합은 모두 $\sum_{i,j}|x_{ij}|^2$이다. 각 대각성분이 해당 열 또는 행의 노름 제곱이기 때문이다.

역으로 $A\succeq0$이고 양의 고윳값만 모은 대각행렬이 $\Lambda_r$, 대응하는 정규직교 고유벡터를 모은 행렬이 $Q_r$이면

$$A=LL^*=B^*B,\qquad L=Q_r\Lambda_r^{1/2},\qquad B=L^*.$$

$L$의 열은 $r$개이며 독립이다. $A=0$이면 빈 열을 갖는 인수의 곱으로 해석한다. 일반적으로 $MM^*$가 양의 준정부호인 이유는 $x^*MM^*x=\|M^*x\|^2$이기 때문이다. $M$이 정사각일 때 이 곱이 양의 정부호일 조건은 $M$이 가역인 것이다.

### 6.1.2. 선도 주행렬식과 모든 주행렬식

첨자 집합 $J$에 대해 $A[J,J]$는 같은 첨자의 행·열을 고른 **주부분행렬 (principal submatrix)**, 그 행렬식은 **주행렬식(principal minor)** 이다. $J=\{1,\ldots,k\}$로 고른 행렬을 $A_k$, 선도 주부분행렬(leading principal submatrix) 이라하고, 그 행렬식을 $D_k$라 한다. $D_k$는 **선도 주행렬식 (leading principal minor)** 이다.

**정리 6.3. 주행렬식에 의한 정부호 판정 (Sylvester 판정법)**

$A=A^*\in F^{n\times n}$에서 다음이 성립한다.

| 성질 | 필요충분조건 |
|---|---|
| $A\succ0$ | 모든 $k=1,\ldots,n$에 대해 $D_k>0$ |
| $A\succeq0$ | 모든 비어 있지 않은 $J$에 대해 $\det A[J,J]\ge0$ |
| $A\prec0$ | 모든 $k=1,\ldots,n$에 대해 $(-1)^k D_k>0$ |
| $A\preceq0$ | 모든 비어 있지 않은 $J$에 대해 $(-1)^{\|J\|}\det A[J,J]\ge0$ |

**증명.**

1. 양의 정부호이면 모든 선도 주행렬식이 양수다

$A\succ0$이라 하고 $k\in\{1,\ldots,n\}$를 고정한다. 임의의 $z\in F^k\setminus\{0\}$에 대해 $x=\binom z0\in F^n$로 놓는다. $x\ne0$이고, $A$를 처음 $k$개 좌표와 나머지 좌표로 나누어 곱하면

$$
0<x^*Ax
=
\begin{pmatrix}z^*&0\end{pmatrix}
\begin{pmatrix}A_k&B\\B^*&C\end{pmatrix}
\begin{pmatrix}z\\0\end{pmatrix}
=z^*A_kz.
$$

$A_k$는 자기수반이고 이 부등식은 모든 비영벡터 $z$에 대해 성립하므로 $A_k\succ0$이다. 정리 6.1에 의해 $A_k$의 고윳값 $\lambda_1,\ldots,\lambda_k$는 모두 양수다. 05 §5.1.1의 고윳값 곱 공식에 의해, 대수적 중복도를 포함하여 세면

$$
D_k=\det A_k=\prod_{i=1}^k\lambda_i>0.
$$

2. 모든 선도 주행렬식이 양수이면 양의 정부호다

행렬의 크기 $n$에 대해 귀납한다. $n=1$이면 $A=(a)$이고 $a=D_1>0$이다. 따라서 $t\ne0$에서 $a|t|^2>0$이므로 $A\succ0$이다.

이제 크기 $n-1$의 자기수반행렬에서 명제가 성립한다고 가정한다. 크기 $n$인 $A$의 모든 선도 주행렬식이 양수라 하고,

$$
A=\begin{pmatrix}a&b^*\\b&C\end{pmatrix},
\qquad a=D_1>0,\qquad
S=C-\frac{bb^*}{a}
$$

로 둔다. $C=C^*$이고 $a$가 양의 실수이므로 $S$는 크기 $n-1$인 자기수반행렬이다.

**먼저 귀납가정을 $S$에 적용할 수 있는지 확인한다.** $1\le j\le n-1$에 대해 $b_j$를 $b$의 첫 $j$개 성분, $C_j$를 $C$의 $j$차 선도 주부분행렬이라 하자. 그러면

$$
A_{j+1}=\begin{pmatrix}a&b_j^*\\b_j&C_j\end{pmatrix},
\qquad
S_j=C_j-\frac{b_jb_j^*}{a}
$$

이며 $S_j$는 $S$의 $j$차 선도 주부분행렬이다. 다음 블록 곱에서 왼쪽 아래 성분이 어떻게 소거되는지 확인할 수 있다.

$$
\begin{pmatrix}1&0\\-b_j/a&I_j\end{pmatrix}
\begin{pmatrix}a&b_j^*\\b_j&C_j\end{pmatrix}
=
\begin{pmatrix}
a&b_j^*\\
-b_j+b_j&C_j-b_jb_j^*/a
\end{pmatrix}
=
\begin{pmatrix}a&b_j^*\\0&S_j\end{pmatrix}.
$$

첫 번째 인수는 대각원소가 모두 $1$인 하삼각행렬이므로 행렬식이 $1$이다. 오른쪽은 블록 상삼각행렬이므로 행렬식이 $a\det S_j$이다. 따라서

$$
D_{j+1}=a\det S_j,\qquad \det S_j=\frac{D_{j+1}}a>0.
$$

이 계산은 모든 $j=1,\ldots,n-1$에 대해 성립한다. 그러므로 $S$의 모든 선도 주행렬식이 양수이고, 귀납가정에 의해 $S\succ0$이다.

**이제 $S\succ0$에서 $A\succ0$을 도출한다.** 임의의 비영벡터 $x=\binom tz$를 택한다. $a$가 실수이므로 완전제곱을 전개하면

$$
a\left|t+\frac{b^*z}{a}\right|^2
=a|t|^2+\bar t\,b^*z+t\,z^*b+\frac{|b^*z|^2}{a}
$$

이다. 또한 $|b^*z|^2=z^*bb^*z$이므로

$$
\begin{aligned}
x^*Ax
&=a|t|^2+\bar t\,b^*z+t\,z^*b+z^*Cz\\
&=a\left|t+\frac{b^*z}{a}\right|^2+z^*Sz.
\end{aligned}
$$

$z\ne0$이면 $z^*Sz>0$이고 첫째 항은 음이 아니다. $z=0$이면 $x\ne0$이므로 $t\ne0$이고, 위 식은 $a|t|^2>0$이다. 따라서 모든 비영벡터 $x$에서 $x^*Ax>0$이며, 이로써 $A\succ0$이다.

3. 양의 준정부호 판정은 모든 주행렬식을 사용한다

먼저 $A\succeq0$이라 하자. 비어 있지 않은 $J$를 고르고 $z\in F^{|J|}$의 성분을 $J$의 좌표에 넣고 나머지 좌표를 $0$으로 둔 벡터를 $x\in F^n$이라 하자. 그러면

$$
z^*A[J,J]z=x^*Ax\ge0.
$$

따라서 $A[J,J]\succeq0$이다. 정리 6.1에 의해 그 고윳값들은 모두 음이 아니므로, 그 곱인 $\det A[J,J]$도 음이 아니다.

역으로 모든 비어 있지 않은 $J$에 대해 $\det A[J,J]\ge0$이라 하자. $\varepsilon>0$을 고정한다. $A+\varepsilon I_n$의 $k$차 선도 주부분행렬은 $A_k+\varepsilon I_k$이고, 그 행렬식은

$$
\det(A_k+\varepsilon I_k)
=\sum_{J\subseteq\{1,\ldots,k\}}
\varepsilon^{k-|J|}\det A[J,J]
$$

이다. 이 등식은 **열에 대한 행렬식의 다중선형성**에서 나온다. 구체적으로 $A_k$의 $j$번째 열을 $c_j$라 하면 $A_k+\varepsilon I_k$의 $j$번째 열은 $c_j+\varepsilon e_j$이다. 전개에서 $c_j$를 선택한 열들의 집합을 $J$라 하면, 나머지 $k-|J|$개 열에서는 각각 $\varepsilon$을 꺼낼 수 있다. 그 열들은 이제 $e_j$이므로, 각 열을 따라 여인수 전개하면 그 열과 같은 번호의 행만 남아 해당 행과 열이 함께 제거된다. 제거되는 원소는 매 단계에서 대각 위치에 있으므로 여인수 부호는 $+1$이다. 최종적으로 남는 행렬식은 $\det A[J,J]$이다. 따라서 각 $J$는 위 합에 정확히 한 항을 기여한다.

빈 집합의 주행렬식은 $1$로 약속하므로 $J=\varnothing$인 항은 $\varepsilon^k>0$이다. 다른 항은 가정에 의해 모두 음이 아니다. 따라서 모든 $k$에 대해 $\det(A_k+\varepsilon I_k)>0$이고, **2단계에서 증명한 양의 정부호 판정**에 의해 $A+\varepsilon I_n\succ0$이다.

이제 임의의 $x\ne0$을 고정하면 모든 $\varepsilon>0$에 대해

$$
x^*(A+\varepsilon I_n)x=x^*Ax+\varepsilon\|x\|^2>0.
$$

$\varepsilon\downarrow0$으로 보내면 $x^*Ax\ge0$을 얻는다. $x=0$에서는 이차형식의 값이 $0$이므로, 정의에 의해 $A\succeq0$이다.

4. 음의 정부호와 음의 준정부호는 $-A$에 판정법을 적용한다

정의에 의해 $A\prec0$은 $-A\succ0$과 동치이고, $A\preceq0$은 $-A\succeq0$과 동치다. $j$차 주부분행렬에서 각 열에 $-1$이 곱해지므로

$$
\det((-A)[J,J])=(-1)^{|J|}\det A[J,J].
$$

특히 $J=\{1,\ldots,k\}$이면 이 값은 $(-1)^kD_k$이다. 이를 $-A$에 대한 양의 정부호 및 양의 준정부호 판정에 각각 대입하면 표의 마지막 두 조건을 얻는다. $\square$

**예제 6.1.** $\begin{pmatrix}2&1\\1&3\end{pmatrix}$는 $D_1=2,D_2=5$이므로 양의 정부호다. $\text{diag}(0,-1)$은 두 선도 주행렬식이 모두 $0$인데, $\{2\}$의 주행렬식이 $-1$이므로 양의 준정부호 조건을 위배한다. 또한 $\det(-I_2)=1$이지만 $-I_2$는 음의 정부호다. 행렬식 하나를 이용하면 이 두 정부호를 구별할 수 없다.

### 6.1.3. 합동과 Sylvester 관성법칙

#### 합동과 이차형식의 좌표변환

$A=A^*\in F^{n\times n}$이라 하자. $A$가 정하는 이차형식은 벡터 $x\in F^n$에 실수 $q_A(x)=x^*Ax$를 대응시키는 함수다.

가역행렬 $C\in F^{n\times n}$에 대해 $B=C^*AC$이면, $A$와 $B$가 **합동(congruent)** 이라고 한다. $B^*=C^*A^*C=B$이므로 $B$도 자기수반이다. 이차형식에서 기존 좌표 $x$를 새 좌표 $y$로 $x=Cy$와 같이 표현하면

$$
q_A(Cy)=(Cy)^*A(Cy)=y^*(C^*AC)y=q_B(y)
$$

가 된다. 즉, $A$와 $B$는 같은 이차형식을 서로 다른 좌표에서 표현한 행렬이다.

위 계산은 직사각행렬 $C\in F^{n\times m}$에도 성립한다. 이 경우 $B=C^*AC\in F^{m\times m}$이고 다음을 얻는다.

- $A\succeq0$이면 모든 $y\in F^m$에 대해 $q_B(y)=q_A(Cy)\ge0$이므로 $B\succeq0$이다.
- $A\succ0$일 때 $B\succ0$일 필요충분조건은 $\ker C=\{0\}$, 즉 $C$의 열들이 선형독립인 것이다. 실제로 $\ker C=\{0\}$이면 $y\ne0$에서 $Cy\ne0$이므로 $q_B(y)>0$이다. 반대로 $\ker C$에 비영벡터 $y$가 있으면 $q_B(y)=q_A(0)=0$이므로 $B$는 양의 정부호 조건을 만족하지 않는다.

#### 관성(Inertia)의 정의

자기수반행렬 $A$의 고윳값은 모두 실수다. 대수적 중복도를 포함하여 양의 고윳값의 개수를 $n_+(A)$, 음의 고윳값의 개수를 $n_-(A)$, 영 고윳값의 개수를 $n_0(A)$라 한다. 순서쌍이 아닌 세 값의 순서 있는 목록

$$
\text{In}(A)=\bigl(n_+(A),n_-(A),n_0(A)\bigr)
$$

을 $A$의 **관성 (Inertia)** 이라 한다. 세 수의 합은 $n$이다.

**정리 6.4 (Sylvester 관성법칙).** $A=A^*\in F^{n\times n}$이고 $C\in F^{n\times n}$가 가역이면, $B=C^*AC$에 대해

$$
\text{In}(B)=\text{In}(A)
$$

가 성립한다.

**증명.**

두 공간의 차원이 같음으로 논리가 완성되는게 아니라, 직접 양의 고윳값 갯수를 비교해야한다. 이에 1단계를 먼저 증명한다.

**1. 양의 고윳값의 개수를 부분공간의 차원으로 표현한다.** 스펙트럼 정리에 의해 $A$에는 정규직교 고유기저 $q_1,\ldots,q_n$이 존재한다. 대응하는 고윳값을 $\lambda_1,\ldots,\lambda_n$이라 하자. 양의 고윳값에 대응하는 기저벡터들이 생성하는 공간과 나머지 기저벡터들이 생성하는 공간을 각각

$$
E_+=\text{span}\{q_i:\lambda_i>0\},\qquad E_{\le0}=\text{span}\{q_i:\lambda_i\le0\}
$$

로 둔다. 이 벡터들은 전체 고유기저를 둘로 나눈 것이므로 $\dim E_+=n_+(A)$이고 $\dim E_{\le0}=n-n_+(A)$이다.

임의의 $x=\sum_{i=1}^n z_iq_i$에 대해 $Ax=\sum_{i=1}^n \lambda_i z_iq_i$이다. 고유기저의 정규직교성을 사용하면

$$
q_A(x)=x^*Ax=\sum_{i=1}^n\lambda_i|z_i|^2
$$

이다. 따라서 $x\in E_+\setminus\{0\}$이면 양의 고윳값에 해당하는 항만 남고 그중 적어도 한 항이 양수이므로 $q_A(x)>0$이다. 한편 $x\in E_{\le0}$이면 양의 고윳값에 해당하는 좌표가 모두 $0$이므로 $q_A(x)\le0$이다.

이제 부분공간 $S\le F^n$에서 $\dim S>n_+(A)$라고 하자. 부분공간의 차원 공식에 의해

$$
\begin{aligned}
\dim(S\cap E_{\le0})
&=\dim S+\dim E_{\le0}-\dim(S+E_{\le0})\\
&\ge \dim S+(n-n_+(A))-n\\
&=\dim S-n_+(A)>0.
\end{aligned}
$$

따라서 $S\cap E_{\le0}$에 비영벡터 $x$가 존재한다. 이 벡터는 $S$에 속하면서 $q_A(x)\le0$을 만족하므로, $S$의 모든 비영벡터에서 $q_A$가 양수일 수는 없다. 반면 $E_+$에서는 그 조건이 성립한다. 그러므로,

양의 고윳값 갯수는 모든 비영벡터 $x$에 대해 $q_A(x)>0$을 만족하는 부분공간 $S\le F^n$의 최대 차원으로 표현할 수 있다:

$$
n_+(A)=\max\bigl\{\dim S:S\le F^n,\ 
q_A(x)>0\text{ for every }x\in S\setminus\{0\}\bigr\}.
$$

양의 고윳값이 하나도 없으면 이 최대 차원은 $0$이고, 영부분공간 $\{0\}$에서 달성된다.

**2. 합동변환이 이 최대 차원을 보존함을 보인다.** 부분공간 $S\le F^n$에 대해 $CS=\{Cy:y\in S\}$라 하자. $C$가 가역이므로 $y\mapsto Cy$는 $S$에서 $CS$로의 선형 동형이다. 따라서 $\dim S=\dim CS$이고, $S$의 비영벡터들은 $CS$의 비영벡터들과 일대일로 대응한다. 이 대응에서 $q_B(y)=q_A(Cy)$이므로

$$
q_B(y)>0\text{ for every }y\in S\setminus\{0\}
\quad\Longleftrightarrow\quad
q_A(x)>0\text{ for every }x\in CS\setminus\{0\}.
$$

또한 $A$ 쪽의 임의의 부분공간 $T$는 $S=C^{-1}T$를 택하면 $T=CS$로 얻어진다. 따라서 양의 부호 조건을 만족하는 부분공간의 가능한 차원은 $A$와 $B$에서 모두 같다. 1단계의 최대 차원 공식에 의해 $n_+(B)=n_+(A)$이다.

**3. 음의 고윳값과 영 고윳값의 개수를 구한다.** $-B=C^*(-A)C$이므로 위에서 증명한 양의 고윳값 개수의 보존을 $-A$와 $-B$에 적용하면

$$
n_-(B)=n_+(-B)=n_+(-A)=n_-(A)
$$

이다. 마지막으로 두 행렬의 크기가 같으므로

$$
n_0(B)=n-n_+(B)-n_-(B)
      =n-n_+(A)-n_-(A)=n_0(A).
$$

따라서 세 개수가 모두 보존된다. $\square$

**예제.** $A=\text{diag}(2,-3,0)$과 $C=\text{diag}(1/\sqrt2,1/\sqrt3,1)$에 대해

$$
C^*AC=\text{diag}(1,-1,0).
$$

합동변환을 거치며 양의 고윳값은 $2$에서 $1$로, 음의 고윳값은 $-3$에서 $-1$로 바뀌지만, 두 행렬의 관성은 모두 $(1,1,1)$이다.

## 6.2. 제곱근과 LU 분해
### 6.2.1. 자기수반 제곱근

#### 양의 준정부호 제곱근의 존재와 유일성

$A\in F^{n\times n}$에 대해 $H^2=A$를 만족하는 행렬 $H\in F^{n\times n}$을 **$A$의 제곱근(square root)** 이라 한다. 여기서 $H^2=H^*H$는 행렬곱이다.

**정리.** $A$가 양의 준정부호이면, $H^2=A$를 만족하는 양의 준정부호행렬 $H$가 유일하게 존재한다. 이 행렬을 $A^{1/2}$로 쓴다.

**존재성.** $A\succeq0$이므로 스펙트럼 정리에 의해

$$
A=Q\Lambda Q^*,\qquad
Q^*Q=QQ^*=I,\qquad
\Lambda=\text{diag}(\lambda_1,\ldots,\lambda_n),\quad \lambda_i\ge0
$$

로 쓸 수 있다. 각 $\sqrt{\lambda_i}$는 음이 아닌 실수 제곱근으로 택하고, 다음과 같이 둔다.

$$
H=Q\Lambda^{1/2}Q^*,\qquad
\Lambda^{1/2}=\text{diag}(\sqrt{\lambda_1},\ldots,\sqrt{\lambda_n}).
$$

$\Lambda^{1/2}$가 실수 대각행렬이므로 $H^*=H$이다. 또한 임의의 $x\in F^n$에 대해 $z=Q^*x$로 놓으면

$$
x^*Hx=z^*\Lambda^{1/2}z
=\sum_{i=1}^n\sqrt{\lambda_i}|z_i|^2\ge0
$$

이므로 $H\succeq0$이다. 마지막으로 $Q^*Q=I$를 이용하면

$$
H^2=Q\Lambda^{1/2}(Q^*Q)\Lambda^{1/2}Q^* =Q\Lambda Q^*=A
$$

이다.

**유일성.** $G\succeq0$이고 $G^2=A$라고 하자. 그러면 $GA=GG^2=G^2G=AG$이다. 따라서 $v$가 $A$의 고유공간 $E_\lambda(A)=\ker(A-\lambda I)$에 속하면

$$
A(Gv)=G(Av)=G(\lambda v)=\lambda Gv
$$

이므로 $Gv$도 같은 공간에 속한다. 이 성질 덕분에 $G$를 $E_\lambda(A)$에서 그 공간으로 작용하는 사상으로 제한할 수 있다. 이 제한사상은 원래 내적을 그대로 사용하면 자기수반이고, $v^*Gv\ge0$이므로 양의 준정부호다.

이 제한사상의 고유벡터 $u\ne0$와 고윳값 $\mu$에 대해 $Gu=\mu u$이다. $u\in E_\lambda(A)$이므로

$$
\mu^2u=G^2u=Au=\lambda u.
$$

따라서 $\mu^2=\lambda$이고, $\mu\ge0$이므로 $\mu=\sqrt{\lambda}$이다. 제한사상은 자기수반이므로 그 공간에 정규직교 고유기저가 있다. 그 기저의 모든 벡터에 $\sqrt{\lambda}$를 곱하므로, 결국 **$E_\lambda(A)$의 모든 벡터**에 대해 $Gv=\sqrt{\lambda}\,v$이다. $A$의 고유공간들이 $F^n$ 전체를 생성하므로 이 작용이 $G$를 유일하게 정한다. 따라서 $G=H=A^{1/2}$이다. $\square$

유일성은 양의 준정부호 제곱근에 대한 것이다. 예를 들어 $I$와 $-I$는 둘 다 $I$의 자기수반 제곱근이고, 이 중 양의 준정부호인 것은 $I$이다. 한편 실수 $1\times1$ 행렬 $(-1)$은 $h^2=-1$인 실수 $h$가 없으므로 실수 제곱근을 갖지 않는다.

#### 양의 정부호행렬의 거듭제곱과 로그

$A\succ0$이면 모든 $\lambda_i>0$이므로, 임의의 $\alpha\in\mathbb R$에 대해 다음과 같이 정의할 수 있다.

$$
A^\alpha=Q\text{diag}(\lambda_1^\alpha,\ldots,\lambda_n^\alpha)Q^*, \qquad
\log A=Q\text{diag}(\log\lambda_1,\ldots,\log\lambda_n)Q^*.
$$

각 고유공간 $E_\lambda(A)$에서 $A^\alpha$와 $\log A$는 각각 $\lambda^\alpha$와 $\log\lambda$를 곱한다. 따라서 중복 고윳값의 고유공간에서 정규직교기저를 바꾸어도 두 행렬은 그대로다. 특히 역행렬을 취하면 각 대각원소가 역수로 바뀌므로

$$
(A^{1/2})^{-1}
=Q\text{diag}(\lambda_1^{-1/2},\ldots,\lambda_n^{-1/2})Q^*
=(A^{-1})^{1/2}
$$

이다. 행렬식은 대수적 중복도를 포함한 고윳값의 곱이므로

$$
\det(A^{1/2})=\prod_{i=1}^n\sqrt{\lambda_i}
=\sqrt{\prod_{i=1}^n\lambda_i}
=\sqrt{\det A}
$$

이다.

#### Newton 반복으로 제곱근 구하기

$A\succ0$이라 하고 다음 반복을 생각하자.

$$
X_0=I,\qquad X_{j+1}=\frac12(X_j+X_j^{-1}A),\qquad j\ge0.
$$

**모든 단계에서 역행렬이 존재하는 이유.** $A=Q\Lambda Q^*$라 하자. $Q^*X_0Q=I$이므로 첫 단계에서 $X_0$는 $A$의 고유기저에서 양의 대각행렬로 표현된다. 이제

$$
Q^*X_jQ=\text{diag}(s_{j,1},\ldots,s_{j,n}),\qquad s_{j,i}>0
$$

이라고 가정하자. 모든 대각원소가 양수이므로 $X_j$는 가역이다. 반복식의 양변에 왼쪽에서 $Q^*$, 오른쪽에서 $Q$를 곱하면, $Q^*X_j^{-1}AQ=(Q^*X_jQ)^{-1}\Lambda$이므로

$$
Q^*X_{j+1}Q
=\text{diag}\left(
\frac{s_{j,1}+\lambda_1/s_{j,1}}2,\ldots,
\frac{s_{j,n}+\lambda_n/s_{j,n}}2
\right).
$$

$\lambda_i>0$이고 $s_{j,i}>0$이므로 새 대각원소도 모두 양수다. 따라서 귀납적으로 모든 단계가 잘 정의된다.

**각 대각원소의 수렴.** 한 $\lambda>0$에 대응하는 수열을 $s_j$로 쓰면

$$
s_0=1,\qquad s_{j+1}=\frac12\left(s_j+\frac{\lambda}{s_j}\right).
$$

이 식은 $s^2-\lambda=0$에 Newton 방법을 적용한 스칼라 반복이다. $s_j>0$이므로

$$
s_{j+1}-\sqrt{\lambda}
=\frac{s_j^2-2s_j\sqrt{\lambda}+\lambda}{2s_j}
=\frac{(s_j-\sqrt{\lambda})^2}{2s_j}\ge0.
$$

따라서 첫 반복 이후에는 $s_j\ge\sqrt{\lambda}$이다. 이때 $s_j^2\ge\lambda$이므로 $\lambda/s_j\le s_j$이고, 두 수의 평균인 $s_{j+1}$도 $s_j$ 이하이다. 그러므로 $(s_j)_{j\ge1}$은 아래로 $\sqrt{\lambda}$에 의해 제한되는 단조감소 수열이다. 극한 $s$가 존재하며 $s\ge\sqrt{\lambda}>0$이다. 반복식에 극한을 취하면 $s=(s+\lambda/s)/2$이므로 $s^2=\lambda$이다. 따라서 $s=\sqrt{\lambda}$이다.

이 결과를 각 $\lambda_i$에 적용하면 $Q^*X_jQ$의 대각원소가 각각 $\sqrt{\lambda_i}$로 수렴한다. $Q$는 고정되어 있으므로 $X_j$는 $Q\Lambda^{1/2}Q^*=A^{1/2}$로 수렴한다.
### 6.2.2. LU, LDU와 $LDL^*$

#### 행 교환 없는 LU 분해

$L$이 **단위 하삼각행렬**이라는 것은 대각 위의 원소가 모두 $0$이고 대각원소가 모두 $1$이라는 뜻이다. $U$가 **상삼각행렬**이라는 것은 대각 아래의 원소가 모두 $0$이라는 뜻이다. 여기서는 주어진 행 순서 그대로 $A=LU$로 분해하는 조건을 구한다.

**정리 6.5.** 가역행렬 $A\in F^{n\times n}$에 대해, 처음 $k$개 행과 처음 $k$개 열을 골라 만든 선도 주부분행렬을 $A_k$라 하고 $D_k=\det A_k$라 하자. 다음 두 조건은 동치다.

1. 단위 하삼각행렬 $L$과 상삼각행렬 $U$가 존재하여 $A=LU$이다.
2. 모든 $k=1,\ldots,n$에서 $D_k\ne0$이다.

분해가 존재하면 $L$과 $U$는 각각 유일하다.

**증명.**

**1. 분해가 존재하면 모든 선도 주행렬식이 비영이다.** $A=LU$라고 하자. $L_k,U_k$를 각각 $L,U$의 $k$차 선도 주부분행렬이라 한다. $L$은 하삼각이므로 처음 $k$개 행과 나머지 행을 나누어 보면

$$
L=\begin{pmatrix}L_k&0\\L_{21}&L_{22}\end{pmatrix},
\qquad
U=\begin{pmatrix}U_k&U_{12}\\0&U_{22}\end{pmatrix}.
$$

곱의 왼쪽 위 블록은 $L_kU_k+0\cdot0=L_kU_k$이므로 $A_k=L_kU_k$이다. $k=n$에서는 이 등식이 곧 $A=LU$이다.

$L$의 대각원소가 모두 $1$이므로 $\det L=1$이다. 따라서 $\det A=\det L\det U=\det U\ne0$이다. $U$는 상삼각이므로 $\det U=\prod_{i=1}^n u_{ii}$이고, 이 곱이 비영이려면 모든 $u_{ii}$가 비영이어야 한다. 따라서 각 $k$에 대해

$$
D_k=\det(L_kU_k)=\det L_k\det U_k
=\prod_{i=1}^k u_{ii}\ne0
$$

이다.

**2. 모든 선도 주행렬식이 비영이면 분해가 존재한다.** 행렬의 크기 $n$에 대해 귀납한다. $n=1$이면 $A=(a)$에서 $L=(1)$, $U=(a)$로 두면 된다. 이제 크기 $n-1$에서 명제가 성립한다고 가정하고, 모든 선도 주행렬식이 비영인 크기 $n$의 행렬을 다음과 같이 나눈다.

$$
A=\begin{pmatrix}a&b\\c&E\end{pmatrix},
\qquad a=D_1\ne0,
$$

여기서 $b$는 $1\times(n-1)$ 행벡터, $c$는 $(n-1)\times1$ 열벡터다. 첫 열에서 $a$ 아래의 성분을 소거하면 오른쪽 아래에 $S=E-\frac{cb}{a}$가 남는다. 실제로

$$
\begin{pmatrix}1&0\\-c/a&I_{n-1}\end{pmatrix}
\begin{pmatrix}a&b\\c&E\end{pmatrix}
=
\begin{pmatrix}a&b\\0&S\end{pmatrix}.
$$

**귀납가정을 $S$에 적용하려면 $S$의 모든 선도 주행렬식이 비영인지 확인해야 한다.** $S_j$를 $S$의 $j$차 선도 주부분행렬이라 하자. $b_j,c_j,E_j$를 각각 $b,c,E$의 처음 $j$개 좌표에 해당하는 블록이라 하면

$$
A_{j+1}=\begin{pmatrix}a&b_j\\c_j&E_j\end{pmatrix},
\qquad
S_j=E_j-\frac{c_jb_j}{a}.
$$

$A_{j+1}$에 같은 소거를 적용하면

$$
\begin{pmatrix}1&0\\-c_j/a&I_j\end{pmatrix}A_{j+1}
=\begin{pmatrix}a&b_j\\0&S_j\end{pmatrix}.
$$

왼쪽 소거행렬의 행렬식은 $1$이고 오른쪽 블록 상삼각행렬의 행렬식은 $a\det S_j$이므로

$$
D_{j+1}=a\det S_j,
\qquad
\det S_j=\frac{D_{j+1}}{a}\ne0.
$$

이는 모든 $j=1,\ldots,n-1$에 대해 성립한다. 특히 $j=n-1$에서는 $\det S\ne0$이므로 $S$가 가역이다. 따라서 귀납가정에 의해 $S=\widehat L\widehat U$로 분해할 수 있다. 여기서 $\widehat L$은 단위 하삼각행렬이고 $\widehat U$는 상삼각행렬이다.

이제 다음 두 행렬을 택한다.

$$
L=\begin{pmatrix}1&0\\c/a&\widehat L\end{pmatrix},
\qquad
U=\begin{pmatrix}a&b\\0&\widehat U\end{pmatrix}.
$$

$L$과 $U$는 각각 요구한 삼각 구조를 가지며, 직접 곱하면

$$
LU=\begin{pmatrix}
a&b\\
c&cb/a+\widehat L\widehat U
\end{pmatrix}
=\begin{pmatrix}a&b\\c&E\end{pmatrix}
=A
$$

이다. 마지막 등식에는 $\widehat L\widehat U=S=E-cb/a$를 사용했다.

**3. 분해는 유일하다.** $A=L_1U_1=L_2U_2$인 두 분해가 있다고 하자. 각 $L_i$는 단위 하삼각이므로 가역이고, $A$가 가역이므로 각 $U_i=L_i^{-1}A$도 가역이다. 등식의 왼쪽에 $L_2^{-1}$, 오른쪽에 $U_1^{-1}$을 곱하면

$$
L_2^{-1}L_1=U_2U_1^{-1}
$$

이다. 단위 하삼각행렬의 역과 곱은 단위 하삼각이므로 왼쪽은 단위 하삼각이다. 가역 상삼각행렬의 역과 곱은 상삼각이므로 오른쪽은 상삼각이다. 따라서 이 공통 행렬은 대각 위와 아래가 모두 $0$이고 대각원소가 모두 $1$인 $I_n$이다. $L_2^{-1}L_1=I_n$에서 $L_1=L_2$를, $U_2U_1^{-1}=I_n$에서 $U_1=U_2$를 얻는다. $\square$

**예제.** $A=\begin{pmatrix}0&1\\1&0\end{pmatrix}$는 $\det A=-1$이므로 가역이다. 그러나 첫 번째 선도 주행렬식은 $D_1=0$이다. 실제로 단위 하삼각 $L$과 상삼각 $U$의 곱에서 첫 행은 $U$의 첫 행과 같으므로, $LU=A$라면 $u_{11}=0$이어야 한다. 그러면 $\det U=0$이어서 $A$의 가역성과 모순이다. 두 행을 바꾸는 순열행렬 $P=\begin{pmatrix}0&1\\1&0\end{pmatrix}$를 왼쪽에서 곱하면 $PA=I_2=I_2I_2$이므로, 바뀐 행 순서에서는 LU 분해가 가능하다.

**행 교환을 포함한 분해.** 정사각행렬에서 $PA=LU$는 특이한 경우에도 구성할 수 있다. 귀납적으로 첫 열이 영이면 행 교환 없이 첫 열 아래의 소거계수를 모두 $0$으로 둔다. 첫 열이 비영이면 비영 성분 하나를 첫 행으로 옮긴 뒤 그 아래를 소거한다. 어느 경우든 첫 순열을 $P_1$이라 하면

$$P_1A=\begin{pmatrix}1&0\\\ell&I\end{pmatrix}\begin{pmatrix}a&b\\0&S\end{pmatrix}.$$

첫 열이 영인 경우 $a=0,\ell=0$으로 둔다. 크기가 하나 작은 $S$에서 $P_2S=L_2U_2$를 구성한다. 그러면

$$
\text{diag}(1,P_2)P_1 A
=\begin{pmatrix}1&0\\P_2\ell&L_2\end{pmatrix}
\begin{pmatrix}a&b\\0&U_2\end{pmatrix}
$$

이다. 이는 소거 후 아래 행을 교환할 때 먼저 기록한 소거계수도 같은 순서로 바꿔야 하는 이유다.

**예제 6.2.** $A=\begin{pmatrix}2&4\\3&7\end{pmatrix}$이면 소거계수는 $3/2$이고

$$L=\begin{pmatrix}1&0\\3/2&1\end{pmatrix},\qquad U=\begin{pmatrix}2&4\\0&1\end{pmatrix}.$$

$Ax=(6,10)^T$를 풀 때 $Lz=(6,10)^T$에서 $z=(6,1)^T$이고, $Ux=z$에서 $x=(1,1)^T$이다. 일반적으로 $PA=LU$이면 $Lz=Pb$, $Ux=z$ 순으로 푼다. 대각곱으로 $\det A=\det(P)\prod_i u_{ii}$도 얻는다.

**부분 피벗 선택.** 현재 소거 열에서 남아 있는 성분 중 절댓값이 가장 큰 것을 피벗으로 고르는 방법이다. 피벗이 $a\ne0$, 그 아래 성분이 $c_i$이면 소거계수는 $c_i/a$이고 $|c_i/a|\le1$이다. 이는 한 단계에서 소거계수의 크기를 제한한다. 예를 들어 $0<\varepsilon<1$인

$$A=\begin{pmatrix}\varepsilon&1\\1&1\end{pmatrix}$$

에서 행 교환 없이 소거하면 계수는 $1/\varepsilon$이다. 두 행을 교환하면

$$PA=\begin{pmatrix}1&0\\\varepsilon&1\end{pmatrix}
\begin{pmatrix}1&1\\0&1-\varepsilon\end{pmatrix}$$

이고 계수는 $\varepsilon$이다. 이 상계는 소거 과정의 모든 중간 원소에 대한 상계와는 구별된다.

**LDU와 $LDL^*$.** 가역 $A$의 비피벗 $LU$에서 $D=\text{diag}(u_{ii})$로 두고 $U=D T$로 쓰면 $T$는 단위 상삼각이다. $A=LDT$의 유일성은 $LU$의 유일성과 $D$가 $U$의 대각으로 결정된다는 사실에서 따른다. $A=A^*$이면 $A=T^*D^*L^*$도 같은 형식의 분해다. 유일성에 의해 $T=L^*$, $D=D^*$이며 $A=LDL^*$이다. 특히 $A\succ0$이면 $D=L^{-1}A(L^*)^{-1}\succ0$이므로 대각이 양수다. 부정치행렬에서 대각 피벗이 막히면 $2\times2$ 블록을 사용할 수 있다. 예를 들어 교환행렬 $\begin{pmatrix}0&1\\1&0\end{pmatrix}$는 어느 순서로 동시에 행과 열을 바꿔도 첫 대각 피벗이 $0$이다.
### 6.2.3. Cholesky 분해

**정리 6.6 (Cholesky 분해).** $A\in F^{n\times n}$이 양의 정부호이면

$$
A=LL^*
$$

를 만족하는 하삼각행렬 $L$이 존재한다. 모든 대각원소 $\ell_{ii}$를 양의 실수로 요구하면 $L$은 유일하다. 이 $L$을 $A$의 **Cholesky 인수**라 한다.

**증명.** $A\succ0$이면 Sylvester 판정법에 의해 모든 선도 주행렬식이 양수다. 따라서 앞 절의 $LDL^*$ 분해를 적용할 수 있다. 단위 하삼각행렬 $L_0$와 실수 대각행렬 $D$에 대해

$$
A=L_0DL_0^*
$$

이다. $D=L_0^{-1}A(L_0^{-1})^*$는 $A$의 가역 합동변환이므로 $D\succ0$이다. 따라서 $D=\text{diag}(d_1,\ldots,d_n)$의 대각원소는 모두 양수다. 실제로 $d_i=e_i^*De_i>0$이다.

이제 $D^{1/2}=\text{diag}(\sqrt{d_1},\ldots,\sqrt{d_n})$으로 놓고 $L=L_0D^{1/2}$로 둔다. 오른쪽에서 대각행렬을 곱하는 것은 $L_0$의 각 열에 해당 대각원소를 곱하는 연산이다. 따라서 $L$은 하삼각이고, $L_0$의 대각원소가 모두 $1$이므로 $L$의 대각원소는 $\sqrt{d_i}>0$이다. 또한

$$
LL^*=L_0D^{1/2}(D^{1/2})^*L_0^*=L_0DL_0^*=A
$$

이므로 분해가 존재한다.

유일성을 보이기 위해, 양의 대각을 갖는 임의의 하삼각 인수 $L$이 $A=LL^*$를 만족한다고 하자. $E=\text{diag}(\ell_{11},\ldots,\ell_{nn})$로 두면 $LE^{-1}$은 $L$의 각 열을 그 열의 대각원소로 나눈 행렬이므로 단위 하삼각이다. $T=LE^{-1}$로 쓰면 $L=TE$이고, 따라서

$$
A=TE^2T^*
$$

이다. 이 식은 왼쪽 인수가 단위 하삼각, 가운데 인수가 대각, 오른쪽 인수가 단위 상삼각인 $LDU$ 분해다. 앞 절에서 보인 $LDU$ 분해의 유일성에 의해 $T=L_0$이고 $E^2=D$이다. $E$의 대각원소는 양수이므로 $E=D^{1/2}$로 유일하게 정해진다. 따라서 $L=TE=L_0D^{1/2}$도 유일하다. $\square$

#### 원소별 계산 공식

$A=LL^*$에서 $(i,j)$ 원소를 비교하면

$$
a_{ij}=\sum_{k=1}^n\ell_{ik}\overline{\ell_{jk}}
=\sum_{k=1}^{\min(i,j)}\ell_{ik}\overline{\ell_{jk}}
$$

이다. 두 번째 등식에서 합의 상한이 $\min(i,j)$인 이유는, $L$이 하삼각이므로 $k>i$이면 $\ell_{ik}=0$이고 $k>j$이면 $\ell_{jk}=0$이기 때문이다.

$L$의 열을 왼쪽부터 차례로 구한다고 하자. $j$번째 열을 계산할 때에는 $k<j$인 열의 원소를 이미 알고 있다. 먼저 $i=j$를 대입하면

$$
a_{jj}=\sum_{k<j}|\ell_{jk}|^2+|\ell_{jj}|^2.
$$

$\ell_{jj}$는 양의 실수여야 하므로

$$
\ell_{jj}=\sqrt{a_{jj}-\sum_{k<j}|\ell_{jk}|^2}
$$

이다. 이제 $i>j$인 행에서는

$$
a_{ij}
=\sum_{k<j}\ell_{ik}\overline{\ell_{jk}}
+\ell_{ij}\overline{\ell_{jj}}.
$$

$\overline{\ell_{jj}}=\ell_{jj}>0$이므로, 방금 구한 대각원소로 나누어

$$
\ell_{ij}
=\frac{a_{ij}-\sum_{k<j}\ell_{ik}\overline{\ell_{jk}}}{\ell_{jj}}
\qquad(i>j)
$$

를 얻는다. $j=1$에서는 빈 합을 $0$으로 두므로 $\ell_{11}=\sqrt{a_{11}}$부터 시작한다.

이 계산이 매 단계 가능한 이유는 정리 6.6이 양의 대각을 갖는 인수의 존재를 보장하기 때문이다. 앞선 열들을 그 인수와 일치하게 계산했다면, 다음 근호 안의 값은 존재가 보장된 인수의 $\ell_{jj}^2>0$과 같다. 따라서 정확한 산술에서는 양의 제곱근을 취한 뒤, 같은 열의 대각 아래 원소들을 계산할 수 있다.

**예제 6.3.** $A=\begin{pmatrix}4&2\\2&3\end{pmatrix}$는 선도 주행렬식이 $4$와 $8$이므로 양의 정부호다. 첫째 열과 둘째 열을 차례로 계산하면

$$
\ell_{11}=\sqrt4=2,\qquad
\ell_{21}=\frac{2}{2}=1,\qquad
\ell_{22}=\sqrt{3-|\ell_{21}|^2}=\sqrt2.
$$

따라서

$$
L=\begin{pmatrix}2&0\\1&\sqrt2\end{pmatrix},
\qquad
LL^T=\begin{pmatrix}4&2\\2&1+2\end{pmatrix}=A.
$$

#### 선형계와 로그행렬식

$Ax=b$에 $A=LL^*$를 대입하면 $L(L^*x)=b$이다. $z=L^*x$로 두면 차례로 풀 두 삼각계가 나온다.

1. 하삼각계 $Lz=b$를 첫 행부터 **전진대입**하여 $z$를 구한다.
2. 상삼각계 $L^*x=z$를 마지막 행부터 **후진대입**하여 $x$를 구한다.

두 삼각행렬의 대각원소가 모두 비영이므로 각 단계의 해는 유일하다. 두 식을 합치면 $LL^*x=Lz=b$이므로, 이렇게 얻은 $x$가 원래 선형계의 해다.

삼각행렬의 행렬식은 대각곱이므로 $\det L=\prod_i\ell_{ii}>0$이다. 또한 $\det L^*=\overline{\det L}$이므로

$$
\det A=\det L\,\det L^*
=|\det L|^2
=\prod_{i=1}^n\ell_{ii}^2,
\qquad
\log\det A=2\sum_{i=1}^n\log\ell_{ii}.
$$

예제 6.3에서는 $2(\log 2+\log\sqrt2)=\log 8$이다. 이 공식으로 08의 다변량 가우스 모형에 등장하는 공분산행렬의 로그행렬식을 Cholesky 인수의 대각원소에서 계산할 수 있다.

**예제 6.3.** $A=\begin{pmatrix}4&2\\2&3\end{pmatrix}$에서 $\ell_{11}=2$, $\ell_{21}=2/2=1$, $\ell_{22}=\sqrt{3-1}=\sqrt2$이다. 따라서

$$L=\begin{pmatrix}2&0\\1&\sqrt2\end{pmatrix},\qquad LL^T=A.$$

이 $L$은 삼각인수다. 직접 곱하면 $(L^2)_{12}=0$인데 $a_{12}=2$이므로 $L^2=A$를 만족하지 않는다. 실수 확률벡터 $z$의 공분산이 $I$라면 $Lz$의 공분산은 $LIL^T=A$이다.

특이한 양의 준정부호행렬에서도 비음수 대각을 갖는 하삼각인수를 구성할 수 있다. 첫 피벗 $a>0$이면 완전제곱 공식에 $t=-b^*z/a$를 대입해 Schur 보완이 양의 준정부호임을 확인하고 그 블록에 귀납을 적용한다. $a=0$이면 $A=G^*G$에서 첫 열의 노름 제곱이 $a=0$이므로 그 열은 $0$이다. 따라서 $A$의 첫 행과 열이 $0$이고, 나머지 블록의 인수를 구해 첫 행과 열에 $0$을 붙이면 된다. 대각에 $0$을 허용한 분해는 여러 개일 수 있다. 예를 들어

$$
\begin{pmatrix}0&0\\s&t\end{pmatrix}
\begin{pmatrix}0&s\\0&t\end{pmatrix}
=\text{diag}(0,1)
\quad(s,t\in\mathbb R,\ s^2+t^2=1,\ t\ge0).
$$

### 6.2.4. 축소 QR (Reduced QR)과 최소제곱

#### 축소 QR의 구성과 두 사영 관련 행렬

$F=\mathbb R$ 또는 $\mathbb C$라 하자. $A=[a_1\ \cdots\ a_n]\in F^{m\times n}$의 열들이 선형독립이라고 가정한다. 그러면 $n\le m$이다. 04의 Gram–Schmidt 정규직교화를 적용하면, 각 단계 $j$에서 $a_j$는 다음과 같이 분해된다.

$$
a_j=\sum_{i=1}^{j-1}(q_i^*a_j)q_i+w_j,
\qquad
w_j=\|w_j\|q_j.
$$

첫째 항은 $a_j$를 앞서 구한 $q_1,\ldots,q_{j-1}$의 생성공간에 정사영한 벡터이고, $w_j$는 그 공간에 직교하는 잔차다. 입력 열들이 선형독립이므로 $a_j$는 앞선 열들의 생성공간에 속하지 않는다. Gram–Schmidt는 단계별로 생성공간을 보존하므로 $w_j\ne0$이다. 따라서 $\|w_j\|>0$이고 $q_j$를 정의할 수 있다.

$Q=[q_1\ \cdots\ q_n]\in F^{m\times n}$이라 하자. 위 분해에서 $a_j$를 만드는 계수들을 $R$의 $j$번째 열에 놓으면 $A=QR$이다. 구체적으로 $R\in F^{n\times n}$의 원소는

$$
r_{ij}=
\begin{cases}
q_i^*a_j,& i<j,\\
\|w_j\|,& i=j,\\
0,& i>j
\end{cases}
$$

이다. $R$은 상삼각이고 모든 대각원소가 양수이므로 가역이다. 이것이 **축소 QR 분해**다.

$Q$의 열들이 정규직교하므로 $(Q^*Q)_{ij}=q_i^*q_j=\delta_{ij}$이고, 따라서 $Q^*Q=I_n$이다. 또 $A=QR$에서 $A$의 각 열은 $Q$의 열들의 선형결합이고, $Q=AR^{-1}$에서 $Q$의 각 열은 $A$의 열들의 선형결합이다. 따라서 $W=\text{Col}A=\text{Col}Q$이다.

$QQ^*$는 $W$로의 정사영이다. 실제로 임의의 $b\in F^m$에 대해 $QQ^*b\in W$이고,

$$
Q^*(b-QQ^*b)=Q^*b-(Q^*Q)Q^*b=0
$$

이므로 $b-QQ^*b$는 $Q$의 모든 열과 직교한다. 따라서 정리 4.9의 정사영 판정 조건을 만족한다. 여기서 $Q^*Q$는 $F^n$의 항등행렬이고, $QQ^*$는 $F^m$에서 $W$로 보내는 정사영행렬이다. $n<m$이면 이 정사영은 $W^\perp$의 모든 벡터를 $0$으로 보낸다.

#### 최소제곱이 상삼각계로 바뀌는 이유

최소제곱문제 $\min_{x\in F^n}\|Ax-b\|^2$를 생각하자. 먼저 $b$를 $W$ 성분과 $W^\perp$ 성분으로 분해한다.

$$
b=QQ^*b+b_\perp,\qquad
b_\perp=(I_m-QQ^*)b\in W^\perp.
$$

이 식과 $A=QR$을 대입하면

$$
Ax-b=Q(Rx-Q^*b)-b_\perp
$$

이다. 첫째 항은 $Q$의 열들의 선형결합이므로 $W$에 속하고, 둘째 항은 $W^\perp$에 속한다. 따라서 피타고라스 항등식을 적용할 수 있다. 또한 임의의 $z\in F^n$에서 $\|Qz\|^2=z^*Q^*Qz=\|z\|^2$이므로

$$
\begin{aligned}
\|Ax-b\|^2
&=\|Q(Rx-Q^*b)\|^2+\|b_\perp\|^2\\
&=\|Rx-Q^*b\|^2+\|b_\perp\|^2.
\end{aligned}
$$

둘째 항은 $x$와 무관하다. 첫째 항은 음이 아니며, $R$이 가역이므로 $Rx=Q^*b$를 만족하는 $x$가 유일하게 존재한다. 그 $x$에서 첫째 항이 $0$이 되므로, **상삼각계 $R\hat x=Q^*b$의 해가 유일한 최소제곱해**다.

계산할 때는 $c=Q^*b$를 먼저 구하고, $R\hat x=c$의 마지막 행부터 후진대입한다.

$$
\hat x_i=\frac{c_i-\sum_{j=i+1}^n r_{ij}\hat x_j}{r_{ii}},
\qquad i=n,n-1,\ldots,1.
$$

각 단계에서 분자에 필요한 $\hat x_j$는 이미 구했고, 분모 $r_{ii}$는 양수다. 적합값과 최소 잔차제곱합은 각각

$$
A\hat x=Q(R\hat x)=QQ^*b,\qquad
\|A\hat x-b\|^2=\|b_\perp\|^2
$$

이다.

#### 일반 행렬의 완전 QR 분해

일반 $A\in F^{m\times n}$에 대해서는 **완전 QR 분해**

$$
A=Q_fR_f,\qquad
Q_f\in F^{m\times m},\qquad R_f\in F^{m\times n}
$$

를 구성할 수 있다. $Q_f$는 유니터리행렬이고, $R_f$는 $i>j$인 위치에서 $(R_f)_{ij}=0$인 위 사다리꼴 행렬이다.

$s=\min(m,n)$이라 하자. $j=1,\ldots,s$에서 다음과 같이 $q_j$를 선택한다.

1. 이미 선택한 $q_1,\ldots,q_{j-1}$의 생성공간에 $a_j$를 정사영하고 그 잔차를 구한다.
2. 잔차가 비영이면 정규화하여 $q_j$로 삼는다. 잔차가 $0$이면 $a_j$가 이미 앞선 벡터들의 생성공간에 속하므로, 그 공간의 직교여공간에서 임의의 단위벡터를 $q_j$로 고른다. 이때 앞선 공간의 차원은 $j-1<m$이므로 그런 단위벡터가 존재한다.

두 경우 모두 $a_j\in\text{span}(q_1,\ldots,q_j)$이다. 따라서 $i>j$인 정규직교 기저벡터 $q_i$는 $a_j$에 직교한다. $s<m$이면 선택한 목록을 $F^m$의 정규직교기저로 확장한다. 이 기저를 열로 갖는 $Q_f$에 대해 $R_f=Q_f^*A$로 정하면 $(R_f)_{ij}=q_i^*a_j=0$ ($i>j$)이고, $Q_fQ_f^*=I_m$이므로 $Q_fR_f=A$이다. $n>m$일 때 $j>m$인 열에는 $i>j$를 만족하는 행 번호가 없으므로 별도의 영 조건이 없다.

완전 QR에서도 유니터리성에 의해 $\|Ax-b\|=\|R_fx-Q_f^*b\|$이다. 앞에서 사용한 **유일한 후진대입 해**는 축소 인수 $R$이 정사각 가역이라는 조건에서 나온다. 열들이 종속이면 최소제곱해의 계수는 여러 개일 수 있으며, 이 경우 SVD를 이용한 최소노름해 계산은 §6.5에서 다룬다.

#### 고전 Gram–Schmidt와 수정 Gram–Schmidt

이미 구한 $q_1,\ldots,q_k$가 정규직교한다고 하자. 새 열 $a$에서 이 방향들의 성분을 제거할 때, **고전 Gram–Schmidt**는 모든 계수 $q_i^*a$를 원래 열 $a$에서 구한다. **수정 Gram–Schmidt**는 한 성분을 뺄 때마다 잔차를 갱신하고, 다음 계수를 그 잔차에서 구한다.

$$
z_0=a,\qquad
z_i=z_{i-1}-(q_i^*z_{i-1})q_i,\qquad i=1,\ldots,k.
$$

정확한 산술에서 두 방식의 잔차가 같은 이유는, $z_{i-1}$에서 이미 빠진 성분들이 모두 $q_1,\ldots,q_{i-1}$ 방향에 있기 때문이다. 각 방향은 $q_i$와 직교하므로 $q_i^*z_{i-1}=q_i^*a$이다. 이를 갱신식에 차례로 적용하면

$$
z_k=a-\sum_{i=1}^k(q_i^*a)q_i
$$

를 얻는다. 유한정밀도에서는 반올림 때문에 계산된 벡터들이 정확히 직교하지 않을 수 있고, 원래 열과 갱신된 잔차에서 계산한 내적도 달라질 수 있다. QR을 구성하는 데 쓰이는 Householder 반사와 Givens 회전은 04 §4.3.2를 참조한다.

**예제 6.4.** 이하에서 같은 행렬로 분해법을 비교한다.

$$A=\begin{pmatrix}1&1\\0&1\\1&0\end{pmatrix},\qquad b=(1,0,0)^T.$$

첫 열을 $\sqrt2$로 나누고, 두 번째 열에서 첫 방향의 성분 $(1,0,1)^T/2$를 빼면 $(1/2,1,-1/2)^T$가 된다. 따라서

$$
Q=\begin{pmatrix}1/\sqrt2&1/\sqrt6\\0&2/\sqrt6\\1/\sqrt2&-1/\sqrt6\end{pmatrix},
\qquad R=\begin{pmatrix}\sqrt2&1/\sqrt2\\0&\sqrt{3/2}\end{pmatrix}.
$$

$Q^Tb=(1/\sqrt2,1/\sqrt6)^T$이므로 둘째 식에서 $x_2=1/3$, 첫째 식에서 $2x_1+x_2=1$이어서 $x_1=1/3$이다. 적합값은 $(2/3,1/3,1/3)^T$, 잔차는 $(1,-1,-1)^T/3$이다. 잔차와 두 열의 내적이 모두 $0$이다.

## 6.3. 특잇값 분해와 극분해

행렬 $A\in F^{m\times n}$은 입력공간 $F^n$에서 출력공간 $F^m$으로 가는 선형사상이다. 두 공간에는 표준내적을 사용하며, $A^*$는 $A$의 켤레전치다. 실수에서는 $A^*=A^T$이고, 아래의 유니터리행렬은 직교행렬이다.

### 6.3.1. 특잇값 분해

특잇값 분해에서는 **입력공간의 정규직교기저 $(v_i)$와 출력공간의 정규직교기저 $(u_i)$를 각각** 선택한다. 사라지지 않는 입력 방향에서는 $Av_i=\sigma_i u_i$이고, 핵에 속하는 입력 방향에서는 $Av_i=0$이다. 따라서 직사각행렬에도 이 분해를 적용할 수 있다.

**정리 6.7 (특잇값 분해, SVD).** $A\in F^{m\times n}$이고 $s=\min(m,n)$이라 하자. 유니터리행렬 $U\in F^{m\times m}$, $V\in F^{n\times n}$와 직사각 대각행렬 $\Sigma\in\mathbb R^{m\times n}$가 존재하여

$$
A=U\Sigma V^*,\qquad
\sigma_1\ge\cdots\ge\sigma_s\ge0
$$

이다. 여기서 $\Sigma_{ii}=\sigma_i$ ($1\le i\le s$)이고, 그 밖의 원소는 모두 $0$이다. 이 $\sigma_i$를 $A$의 **특잇값**이라 한다. 양의 특잇값의 개수는 대수적 중복도를 포함하여 $r(A)=\operatorname{rank}A$와 같다.

**증명.**

**1. $A^*A$에서 입력 방향과 특잇값을 구한다**

$A^*A$는 $F^n$에서 작용하는 자기수반행렬이고, 모든 $x\in F^n$에 대해

$$
x^*A^*Ax=(Ax)^*(Ax)=\|Ax\|^2\ge0
$$

이므로 양의 준정부호다. 또한 $Ax=0$이면 $A^*Ax=0$이고, 역으로 $A^*Ax=0$이면 위 등식에 의해 $\|Ax\|^2=0$이어서 $Ax=0$이다. 따라서 $\ker(A^*A)=\ker A$이다. 두 사상의 정의역이 모두 $F^n$이므로 차원정리에 의해 $r(A^*A)=r(A)$이다.

$r=r(A)$라 두자. 스펙트럼 정리에 의해 $A^*A$의 정규직교 고유기저 $v_1,\ldots,v_n$을 잡을 수 있다. $A^*A$는 양의 준정부호이므로 고윳값은 모두 음이 아니고, 대각화했을 때 비영 대각원소의 개수가 계수와 같으므로 양의 고윳값은 정확히 $r$개다. 양의 고윳값을 내림차순으로 놓으면

$$
A^*Av_i=
\begin{cases}
\sigma_i^2v_i,&1\le i\le r,\\
0,&r<i\le n,
\end{cases}
\qquad
\sigma_1\ge\cdots\ge\sigma_r>0.
$$

$r\le s$이므로 $r<i\le s$에서는 $\sigma_i=0$으로 둔다. $n>m$이라면 $A^*A$에는 직사각 대각선의 길이 $s$에 반영되는 고윳값 외에도 $n-s$개의 영 고윳값이 더 있다.

**2. 양의 특잇값에 대응하는 출력 방향을 구한다**

$i\le r$이면 $\|Av_i\|^2=v_i^*A^*Av_i=\sigma_i^2$이다. 따라서 $Av_i$는 길이가 $\sigma_i$인 비영벡터이고, 이를 정규화하여

$$
u_i=\frac{Av_i}{\sigma_i}
$$

로 둔다. 이 벡터들이 정규직교한다는 것은 다음 계산에서 확인된다.

$$
u_i^*u_j
=\frac{(Av_i)^*(Av_j)}{\sigma_i\sigma_j}
=\frac{v_i^*A^*Av_j}{\sigma_i\sigma_j}
=\frac{\sigma_j^2}{\sigma_i\sigma_j}v_i^*v_j.
$$

$i\ne j$이면 $v_i^*v_j=0$이고, $i=j$이면 분수와 내적이 각각 $1$이다. 따라서 $u_1,\ldots,u_r$는 정규직교한다.

한편 $i>r$이면 $\|Av_i\|^2=v_i^*A^*Av_i=0$이므로 $Av_i=0$이다. 출력공간에서 아직 필요한 벡터 $u_{r+1},\ldots,u_m$은 $u_1,\ldots,u_r$의 직교여공간에서 골라 전체 정규직교기저를 완성한다. $r=0$이면 $A=0$이므로 입력공간과 출력공간에서 각각 임의의 정규직교기저를 택할 수 있다.

**3. 두 기저를 행렬로 모은다**

$U=[u_1\ \cdots\ u_m]$, $V=[v_1\ \cdots\ v_n]$으로 두면 두 행렬은 유니터리다. $AV$의 $i$번째 열은 $Av_i$이고, $U\Sigma$의 $i$번째 열은 $i\le r$이면 $\sigma_i u_i$, $i>r$이면 $0$이다. 따라서 모든 열이 일치하여 $AV=U\Sigma$이다. 오른쪽에서 $V^*$를 곱하면 $A=U\Sigma V^*$를 얻는다. $\square$

#### 분해가 주는 좌표 표현과 부분공간

$U_r=[u_1\ \cdots\ u_r]$, $V_r=[v_1\ \cdots\ v_r]$, $\Sigma_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$로 두면, 양의 특잇값에 해당하는 항만 모아 **compact SVD**를 얻는다.

$$
A=U_r\Sigma_rV_r^*
=\sum_{i=1}^r \sigma_i u_i v_i^*.
$$

임의의 $x\in F^n$에 적용하면

$$
Ax=\sum_{i=1}^r \sigma_i(v_i^*x)u_i.
$$

여기서 $v_i^*x$는 입력의 $v_i$ 방향 좌표이고, $\sigma_i(v_i^*x)$는 출력의 $u_i$ 방향 좌표다. $i>r$에 해당하는 입력 성분은 $A$를 적용하면 사라진다.

$i\le r$에서는 $Av_i=\sigma_i u_i$와 함께

$$
A^*u_i
=\frac{A^*Av_i}{\sigma_i}
=\sigma_i v_i
$$

도 성립한다. 따라서 $AA^*u_i=\sigma_i^2u_i$이다. 이로써 같은 양의 특잇값 제곱 $\sigma_i^2$가 $A^*A$에서는 입력 방향 $v_i$에, $AA^*$에서는 출력 방향 $u_i$에 대응함을 확인할 수 있다.

예를 들어 $\ker A$에 속하려면 독립인 $u_i$의 계수 $\sigma_i(v_i^*x)$가 모두 $0$이어야 한다. 즉 $V$ 좌표의 첫 $r$개가 $0$이다. $A$가 자기수반이면 고윳값 $\lambda_i$의 절댓값이 특잇값이며, 이는 $A^*A=A^2$에서 따른다. 양의 준정부호이면 $U=V$로 스펙트럼 분해와 일치시킬 수 있다. 정사각 $A$에서는 유니터리행렬의 행렬식 절댓값이 $1$이므로 $|\det A|=\prod_{i=1}^n\sigma_i$이다. 이 곱에는 영 특잇값도 포함한다.

| 공간 | 정규직교기저 | 근거 |
|---|---|---|
| $\operatorname{im}A$ | $u_1,\ldots,u_r$ | $Ax$의 전개식과 $u_i=Av_i/\sigma_i$ |
| $\ker A$ | $v_{r+1},\ldots,v_n$ | $Ax=0$일 조건은 $v_i^*x=0$ ($i\le r$)이라는 것 |
| $\operatorname{im}A^*=(\ker A)^\perp$ | $v_1,\ldots,v_r$ | compact SVD의 수반과 $A^*u_i=\sigma_i v_i$ |
| $\ker A^*=(\operatorname{im}A)^\perp$ | $u_{r+1},\ldots,u_m$ | 출력공간의 정규직교기저 확장 |

한편, $A$의 특잇값 분해는 여러 가지 형태로 나타낼 수 있다. 각 형태에서 포함하는 성분은 위 표와 같다.

| 형태 | 세 인수의 크기 | 포함하는 성분 |
|---|---|---|
| 완전 | $m\times m$, $m\times n$, $n\times n$ | 전체 기저 |
| economy | $m\times s$, $s\times s$, $s\times n$ | $s$개 대각성분 |
| compact | $m\times r$, $r\times r$, $r\times n$ | 양의 특잇값 $r$개 |
| 절단 | $m\times k$, $k\times k$, $k\times n$ | 앞의 $k$개 성분 |

**예제 6.5.** 예제 6.4의 $A$에 대해

$$A^TA=\begin{pmatrix}2&1\\1&2\end{pmatrix}.$$

특성다항식은 $(t-3)(t-1)$이다. 각 고유방정식에서 $x_1=x_2$와 $x_1=-x_2$를 얻으므로 $v_1=(1,1)^T/\sqrt2$, $v_2=(1,-1)^T/\sqrt2$이다. 따라서

$$
u_1=Av_1/\sqrt3=(2,1,1)^T/\sqrt6,\qquad
u_2=Av_2=(0,-1,1)^T/\sqrt2.
$$

$A^Tu_3=0$의 두 식은 $u_{31}+u_{33}=u_{31}+u_{32}=0$이므로 $u_3=(1,-1,-1)^T/\sqrt3$을 택할 수 있다. $U=[u_1\ u_2\ u_3]$, $V=[v_1\ v_2]$, $\Sigma=\begin{pmatrix}\sqrt3&0\\0&1\\0&0\end{pmatrix}$이다. $AV=[\sqrt3 u_1\ u_2]=U\Sigma$로 검산된다. 특잇값이 양수일 때 $u_i,v_i$에 같은 단위 절댓값의 스칼라를 곱해도 $u_iv_i^*$는 같다.

### 6.3.2. 오른쪽 극분해

SVD에서는 입력의 $v_i$ 방향이 $\sigma_i$배로 조정되어 출력의 $u_i$ 방향으로 옮겨진다. **오른쪽 극분해**는 이 작용을 두 사상의 합성으로 표현한다. $H$가 입력공간 안에서 각 방향의 길이를 조정하고, $J$가 살아남는 입력 방향을 출력공간으로 옮긴다.

**정리 (오른쪽 극분해).** $A\in F^{m\times n}$에 대해

$$
H=(A^*A)^{1/2}\in F^{n\times n},\qquad
J=U_rV_r^*\in F^{m\times n}
$$

로 두면 $A=JH$이다. 여기서 제곱근은 §6.2.1에서 정의한 유일한 양의 준정부호 제곱근이다. $J$는 $(\ker A)^\perp$에서 길이를 보존하고 $\ker A$에서 $0$으로 작용한다. $H$를 위와 같이 정하고 **$\ker A$에서 $J=0$**을 요구하면 $J$는 유일하다. $r=0$이면 $H=0$, $J=0$이다.

**증명.** SVD에서 $A^*A=V_r\Sigma_r^2V_r^*$이므로, 그 양의 준정부호 제곱근은

$$
H=V_r\Sigma_rV_r^*
$$

이다. 실제로 $H$는 $v_i$에 $i\le r$이면 $\sigma_i$를 곱하고 $i>r$이면 $0$으로 보낸다. 따라서 $H$는 양의 준정부호이고, 제곱하면 각 $v_i$에서 $A^*A$와 같은 작용을 한다. 특히 $\ker H=\ker A$이다.

이제 $V_r^*V_r=I_r$를 사용하면

$$
JH=(U_rV_r^*)(V_r\Sigma_rV_r^*)
=U_r\Sigma_rV_r^*=A
$$

이다. 또 $U_r^*U_r=V_r^*V_r=I_r$이므로

$$
J^*J=V_rV_r^*,\qquad JJ^*=U_rU_r^*.
$$

첫 행렬은 입력공간에서 $(\ker A)^\perp$로의 정사영이고, 둘째 행렬은 출력공간에서 $\operatorname{im}A$로의 정사영이다. 따라서 $x\in(\ker A)^\perp$이면 $J^*Jx=x$이므로

$$
\|Jx\|^2=x^*J^*Jx=x^*x=\|x\|^2
$$

이다. $x\in\ker A$이면 $V_r^*x=0$이므로 $Jx=0$이다. 또한 $Jv_i=u_i$ ($i\le r$)이므로 $J$는 $(\ker A)^\perp$를 $\operatorname{im}A$ 위로 보낸다. 이처럼 자신의 핵의 직교여공간에서 길이를 보존하는 선형사상을 **부분등거리사상**이라 한다.

유일성을 보이기 위해 다른 행렬 $\widetilde J$가 $A=\widetilde JH$를 만족하고 $\ker A$에서 $0$으로 작용한다고 하자. $i\le r$에서는

$$
\sigma_i\widetilde Jv_i
=\widetilde JHv_i
=Av_i
=\sigma_i u_i
$$

이고 $\sigma_i>0$이므로 $\widetilde Jv_i=u_i=Jv_i$이다. $i>r$에서는 $v_i\in\ker A$이므로 $\widetilde Jv_i=0=Jv_i$이다. 두 사상이 입력공간의 전체 기저에서 일치하므로 $\widetilde J=J$이다. $\square$

#### 정사각행렬에서 유니터리 인수를 택하는 경우

$A$가 정사각 가역이면 $\ker A=\{0\}$이고 $r=n$이므로 $J=UV^*$는 유니터리다. 이때 $H$도 가역이어서 $J=AH^{-1}$로 유일하게 결정된다.

$A$가 특이한 정사각행렬이면 위에서 구성한 $J=U_rV_r^*$는 $\ker A$를 $0$으로 보낸다. 한편 완전 SVD의 $U,V$를 이용해 $Q=UV^*$로 두면, $Q$는 유니터리이고 $A=QH$도 성립한다. 실제로 $i\le r$에서는 $QHv_i=\sigma_i Qv_i=\sigma_i u_i=Av_i$이고, $i>r$에서는 $Hv_i=0$이어서 $QHv_i=0=Av_i$이다.

이 경우 $Q$는 $J$가 $(\ker A)^\perp$에서 하는 작용을 그대로 유지하면서, **$\ker A$를 $(\operatorname{im}A)^\perp$로 등거리 동형이 되도록** 확장한다. 두 공간의 차원이 모두 $n-r$이므로 각각의 정규직교기저를 대응시키면 된다. $H$가 $\ker A$를 먼저 $0$으로 보내므로, 이 확장에서 핵 위의 작용을 어떻게 택하더라도 곱 $QH$는 같다.

**예제**

다음 $3\times2$ 실수행렬을 생각하자.

$$
A=\begin{pmatrix}1&1\\0&0\\0&0\end{pmatrix},
\qquad
A^TA=\begin{pmatrix}1&1\\1&1\end{pmatrix}.
$$

직접 곱해 보면 $v_1=(1,1)^T/\sqrt2$와 $v_2=(1,-1)^T/\sqrt2$는 $A^TA$의 정규직교 고유벡터이고, 대응 고윳값은 각각 $2,0$이다. 따라서 특잇값은 $\sqrt2,0$이다. $Av_1=\sqrt2(1,0,0)^T$이므로 $u_1=(1,0,0)^T$이고, $Av_2=0$이다. 따라서 compact SVD는 $A=\sqrt2\,u_1v_1^T$이다.

오른쪽 극분해의 두 인수는

$$
H=\sqrt2\,v_1v_1^T
=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&1\end{pmatrix},
\qquad
J=u_1v_1^T
=\frac1{\sqrt2}\begin{pmatrix}1&1\\0&0\\0&0\end{pmatrix}
$$

이다. 임의의 입력 $x=\alpha v_1+\beta v_2$에 대해 $Hx=\sqrt2\,\alpha v_1$이고, $J$는 단위벡터 $v_1$을 단위벡터 $u_1$로 보낸다. 따라서 $JHx=\sqrt2\,\alpha u_1=Ax$이다. 이 예에서 $H$는 살아남는 방향의 배율 $\sqrt2$를 담당하고, $J$는 그 방향을 $\mathbb R^2$의 $\operatorname{span}(v_1)$에서 $\mathbb R^3$의 $\operatorname{span}(u_1)$로 옮긴다.


## 6.4. 행렬 노름, 조건수와 저계수 근사

### 6.4.1. 노름과 조건수

$$
\|A\|_{\mathrm F}^2=\sum_{i,j}|a_{ij}|^2=\text{tr}(A^*A)=\sum_i\sigma_i^2,\qquad
\|A\|_2=\max_{\|x\|=1}\|Ax\|=\sigma_1.
$$

Frobenius 노름은 성분을 한 벡터로 모은 유클리드 노름이다. 

대각합 등식은 $A^*A$의 대각을 합한 결과이며, SVD에서 그 고윳값은 $\sigma_i^2$와 필요한 만큼의 $0$이다. 유도 노름은 $z=V^*x$에서 $\|Ax\|^2=\sum_{i\le r}\sigma_i^2|z_i|^2\le\sigma_1^2\|x\|^2$이고 최대는 $x=v_1$에서 달성된다. $A=0$이면 두 노름은 모두 $0$이다. 따라서 $\|A\|_2\le\|A\|_{\mathrm F}\le\sqrt{r(A)}\|A\|_2$이며, 두 노름 모두 수반과 좌우 유니터리 곱 아래 불변이다. 수반과 좌우 유니터리 곱은 SVD에서 유니터리 인수만 바꾸거나 위치를 교환하므로 특잇값을 보존한다.

$B=[b_1\ \cdots\ b_\ell]$에 대해 $\|AB\|_{\mathrm F}^2=\sum_j\|Ab_j\|^2\le\|A\|_2^2\|B\|_{\mathrm F}^2$이다. 또한 단위벡터 $x$에 대해 $\|ABx\|\le\|A\|_2\|B\|_2$이므로 $\|AB\|_2\le\|A\|_2\|B\|_2$이다.

최대 열계수 $A$에서 $\kappa_2(A)=\sigma_1/\sigma_n$을 정의한다. 정사각 가역행렬에서는 $\|A\|_2\|A^{-1}\|_2$와 같다. 예를 들어 $Ax=b$에서 $b$만 $b+\delta b$로 바뀌면 $\delta x=A^{-1}\delta b$이고, $b\ne0$이면

$$\frac{\|\delta x\|}{\|x\|}
\le \|A^{-1}\|_2\|A\|_2\,\frac{\|\delta b\|}{\|b\|}.$$

$\|\delta x\|\le\|A^{-1}\|_2\|\delta b\|$와 $\|b\|\le\|A\|_2\|x\|$를 결합한 결과다. $A^*A$의 고윳값은 $\sigma_i^2>0$이므로

$$\kappa_2(A^*A)=\kappa_2(A)^2.$$

예를 들어 $A=\text{diag}(1,10^{-4})$이면 각각 $10^4$와 $10^8$이다. 정규방정식을 직접 구성하면 계수행렬의 조건수가 제곱된다. QR 최소제곱은 $A^*A$를 만들지 않고 $R$을 사용하며, $R^*R=A^*A$이므로 $\kappa_2(R)=\kappa_2(A)$이다.

**Schur 삼각화.** 복소 정사각행렬에는 $A=UTU^*$인 유니터리 $U$와 상삼각 $T$가 존재한다. 단위 고유벡터를 첫 기저벡터로 삼고 정규직교기저로 확장하면 행렬이 $\begin{pmatrix}\lambda&b\\0&A_1\end{pmatrix}$가 된다. 아래 블록을 유니터리로 삼각화하는 귀납법을 적용하고 그 변환을 $\text{diag}(1,U_1)$로 확장한다. 삼각행렬의 대각은 고윳값 목록이므로

$$\|A\|_{\mathrm F}^2=\|T\|_{\mathrm F}^2=\sum_i|\lambda_i|^2+\sum_{i<j}|t_{ij}|^2.$$

따라서 $\sum_i|\lambda_i|^2\le\|A\|_{\mathrm F}^2$이고, 등호이면 $T$가 대각이어서 $A$가 정규다. 역으로 정규행렬이면 스펙트럼 정리로 대각인 $T$를 선택할 수 있다.

### 6.4.2. Eckart–Young–Mirsky 정리

**정리 6.8.** $0\le k<r(A)$이고 $A_k=\sum_{i=1}^k\sigma_i u_i v_i^*$이면

$$
\min_{r(B)\le k}\|A-B\|_2=\sigma_{k+1},
\qquad
\min_{r(B)\le k}\|A-B\|_{\mathrm F}^2=\sum_{i>k}\sigma_i^2.
$$

두 최솟값은 $B=A_k$에서 달성된다. $k\ge r(A)$이면 $A$ 자체가 허용되므로 오차는 $0$이다.

**증명.** $\dim\ker B\ge n-k$이므로 $\ker B$와 $\text{span}(v_1,\ldots,v_{k+1})$의 차원 합이 $n$보다 크다. 교집합에서 단위벡터 $x$를 고르면 $Bx=0$이고 $x=\sum_{i\le k+1}c_iv_i$, $\sum_i|c_i|^2=1$이다. 따라서

$$\|(A-B)x\|^2=\|Ax\|^2=\sum_{i\le k+1}\sigma_i^2|c_i|^2\ge\sigma_{k+1}^2.$$

Frobenius 노름에서는 $P$를 $\text{im}B$의 정사영으로 둔다. $(I-P)B=0$이고 각 열에 직교분해를 적용하면

$$
\|A-B\|_{\mathrm F}^2\ge \|(I-P)(A-B)\|_{\mathrm F}^2
=\sum_{i=1}^m a_i(1-w_i),
$$

여기서 $a_i=\sigma_i^2$ ($i\le r$), $a_i=0$ ($i>r$), $w_i=\|Pu_i\|^2$이다. 마지막 등식은 오른쪽에서 유니터리 $V$를 곱하여 $(I-P)AV$의 각 열의 노름을 합한 결과다. 정사영의 성질로 $0\le w_i\le1$이고,

$$\sum_iw_i=\sum_i u_i^*Pu_i=\text{tr}(U^*PU)=\text{tr}P=r(B)\le k.$$

$k=0$이면 $w_i=0$이다. $k\ge1$이면 $a_i$가 감소하므로

$$
\sum_{i>k}a_iw_i
\le a_k\sum_{i>k}w_i
\le a_k\sum_{i\le k}(1-w_i)
\le\sum_{i\le k}a_i(1-w_i).
$$

따라서 $\sum_i a_iw_i\le\sum_{i\le k}a_i$이며 원하는 하한 $\sum_{i>k}\sigma_i^2$를 얻는다. 마지막으로 $A-A_k$는 SVD의 처음 $k$개 성분만 없앤 행렬이다. 노름 공식에 의해 두 하한이 달성된다. $\square$

**예제 6.6.** 예제 6.5의 계수 $1$ 근사는

$$A_1=\sqrt3u_1v_1^T=\begin{pmatrix}1&1\\1/2&1/2\\1/2&1/2\end{pmatrix}.$$

차이행렬은 $\begin{pmatrix}0&0\\-1/2&1/2\\1/2&-1/2\end{pmatrix}=u_2v_2^T$이므로 두 노름의 오차는 모두 $1$이다. 특잇값이 경계에서 같으면 서로 다른 최적 근사가 나올 수 있다. 예를 들어 $I_2$의 계수 $1$ 근사에서 $\text{diag}(1,0)$과 $\text{diag}(0,1)$은 각각 두 노름에서 오차 $1$을 달성한다.

### 6.4.3. 특잇값의 섭동(perturbation)과 수치적 계수

**정리 6.9.** $A,E\in F^{m\times n}$이고 $1\le k\le\min(m,n)$이면

$$|\sigma_k(A+E)-\sigma_k(A)|\le\|E\|_2.$$

**증명.** 먼저 SVD에서 나오는 최소최대식을 확인한다.

$$\sigma_k(A)=\max_{\dim S=k}\ \min_{\substack{x\in S\\\|x\|=1}}\|Ax\|.$$

$S=\text{span}(v_1,\ldots,v_k)$에서는 $\|Ax\|^2=\sum_{i=1}^k\sigma_i^2|v_i^*x|^2\ge\sigma_k^2$이고 $x=v_k$에서 등호다. 임의의 $k$차원 $S$는 $\text{span}(v_k,\ldots,v_n)$과 비영 교집합을 가지므로 그 교집합의 단위벡터에서 $\|Ax\|^2\le\sigma_k^2$이다. $\sigma_k=0$인 경우도 이 계산에 포함된다. 영 특잇값과 직사각 크기 때문에 남는 $v_i$의 좌표는 $\|Ax\|^2$에 $0$을 기여한다. 따라서 위 최소최대식이 성립한다.

모든 단위벡터 $x$에 대해 $\|(A+E)x\|\le\|Ax\|+\|E\|_2$이다. 각 $S$에서 최솟값을 취하고 다시 $S$에 대해 최댓값을 취하면 $\sigma_k(A+E)\le\sigma_k(A)+\|E\|_2$이다. $A=(A+E)-E$로 같은 논리를 적용하면 역방향도 얻는다. $\square$

**허용오차와 계수.** $\tau\ge0$일 때 $\tau$보다 큰 특잇값의 개수를 $k_\tau$라고 하자. 6.8에 의해

$$k_\tau=\min\{r(B):\|A-B\|_2\le\tau\}.$$

실제로 처음 $k_\tau$개를 유지하면 남은 최대 특잇값은 $\tau$ 이하이다. 유지할 특잇값이 하나도 없으면 영행렬을 쓰며, 모든 양의 특잇값을 유지하면 오차는 $0$이다. $k_\tau>0$인 경우 그보다 작은 계수로 근사하면 최적 오차조차 $\sigma_{k_\tau}>\tau$이다. 예를 들어 $\text{diag}(1,10^{-8})$의 정확한 계수는 $2$이고 허용오차 $\tau=10^{-6}$에서 위 최솟값은 $1$이다. 관측행렬의 교란이 $\|E\|_2\le\eta$이면 기준 $\tau$로부터 거리가 $\eta$보다 큰 특잇값은 정리 6.9에 의해 판정이 바뀌지 않는다.
## 6.5. 일반화역행렬과 Moore–Penrose 역행렬

### 일반화역행렬과 그 사영

$A\in F^{m\times n}$을 선형사상 $A:F^n\to F^m$으로 보자. 행렬 $G\in F^{n\times m}$가

$$
AGA=A
$$

를 만족하면 $G$를 **$A$의 일반화역행렬**이라 한다. 이 조건이 뜻하는 바는 $\text{im}A$의 임의의 벡터 $y=Ax$에 대해 $Gy$가 $y$의 원상 하나를 준다는 것이다. 실제로 $A(Gy)=AGAx=Ax=y$이다.

$AG$는 $F^m$에서, $GA$는 $F^n$에서 작용하는 사상이다. 두 사상은 모두 멱등이다.

$$
(AG)^2=(AGA)G=AG,\qquad
(GA)^2=G(AGA)=GA.
$$

따라서 두 사상은 각각 자신의 상으로의 사영이다. 이때 **$AG$의 상**과 **$GA$의 핵**은 다음과 같이 결정된다.

- **$\text{im}(AG)=\text{im}A$.** 임의의 $y\in F^m$에 대해 $AGy=A(Gy)\in\text{im}A$이다. 반대로 $y\in\text{im}A$이면 $y=Ax$로 쓸 수 있고 $AGy=AGAx=Ax=y$이다. 따라서 $\text{im}A$의 모든 벡터가 $AG$의 출력으로도 나타난다.
- **$\ker(GA)=\ker A$.** $Ax=0$이면 $GAx=G0=0$이다. 반대로 $GAx=0$이면 왼쪽에서 $A$를 곱하여 $Ax=AGAx=0$을 얻는다.

$A$가 정사각 가역행렬이면 $AGA=A$의 양쪽에 각각 $A^{-1}$을 곱해 $G=A^{-1}$을 얻는다. 일반화역행렬은 여러 개일 수 있고, 그에 따라 사영의 방향도 달라질 수 있다. 예를 들어

$$
A=\begin{pmatrix}1&0\\0&0\end{pmatrix},
\qquad
G=\begin{pmatrix}g_{11}&g_{12}\\g_{21}&g_{22}\end{pmatrix}
$$

이면 $AGA=\text{diag}(g_{11},0)$이다. 따라서 $g_{11}=1$인 모든 $G$가 일반화역행렬이다. 이 가운데 $G=\begin{pmatrix}1&1\\0&0\end{pmatrix}$를 택하면 $AG=G$이고, $(AG)^*\ne AG$이다. 이 경우 $AG$는 $(y_1,y_2)^T$를 $(y_1+y_2,0)^T$로 보내는 사영이다. 상은 첫째 좌표축이고, 그 축으로의 정사영은 $(y_1,y_2)^T$를 $(y_1,0)^T$로 보낸다.

### Moore–Penrose 역행렬의 존재와 유일성

**정리 6.10.** 모든 $A\in F^{m\times n}$에 대해 다음 네 조건을 만족하는 $G\in F^{n\times m}$가 유일하게 존재한다.

$$
AGA=A,\qquad GAG=G,\qquad (AG)^*=AG,\qquad (GA)^*=GA.
$$

이 네 조건을 **Penrose 조건**이라 한다. 이를 만족하는 유일한 행렬을 **Moore–Penrose 역행렬**이라 하며 $A^+$로 표기한다.

$r=\text{rank}A>0$이고 $A=U_r\Sigma_r V_r^*$가 compact SVD이면

$$
A^+=V_r\Sigma_r^{-1}U_r^*
$$

이다. $r=0$이면 $A^+=0_{n\times m}$이다.

**증명.**

1. 존재성  
$r>0$이라 하자. Compact SVD에서 $U_r\in F^{m\times r}$와 $V_r\in F^{n\times r}$의 열들은 정규직교하므로 $U_r^*U_r=V_r^*V_r=I_r$이다. $\Sigma_r\in\mathbb R^{r\times r}$의 대각에는 양의 특잇값만 들어 있으므로 $\Sigma_r^{-1}$이 존재한다.

$G=V_r\Sigma_r^{-1}U_r^*$로 두고 두 곱을 계산하면

$$
\begin{aligned}
AG
&=U_r\Sigma_r(V_r^*V_r)\Sigma_r^{-1}U_r^*
=U_rU_r^*,\\
GA
&=V_r\Sigma_r^{-1}(U_r^*U_r)\Sigma_r V_r^*
=V_rV_r^*.
\end{aligned}
$$

$U_rU_r^*$와 $V_rV_r^*$는 수반을 취해도 그대로이므로 세 번째와 네 번째 조건이 성립한다. 첫 번째와 두 번째 조건은 각각 다음 계산으로 확인한다.

$$
\begin{aligned}
AGA
&=(U_rU_r^*)U_r\Sigma_r V_r^*
=U_r(U_r^*U_r)\Sigma_r V_r^*
=A,\\
GAG
&=(V_rV_r^*)V_r\Sigma_r^{-1}U_r^*
=V_r(V_r^*V_r)\Sigma_r^{-1}U_r^*
=G.
\end{aligned}
$$

$r=0$이면 $A=0$이다. 이때 $G=0$은 네 조건을 모두 만족하고, $GAG=G$에서 왼쪽이 $0$이므로 모든 해는 $G=0$이어야 한다.

2. 유일성  
네 조건을 만족하는 행렬을 $G,H$라 하자. 먼저 $AG=AH$와 $GA=HA$를 각각 보인다.

**$AG$와 $AH$는 같은 상을 갖는 정사영이다.** 일반화역행렬의 성질에 의해 둘 다 멱등이고, 세 번째 Penrose 조건에 의해 자기수반이다. 따라서 둘 다 정사영이다. 앞에서 $\text{im}(AG)=\text{im}A$임을 보였고, $H$에도 같은 논리를 적용하면 $\text{im}(AH)=\text{im}A$이다. 같은 부분공간에 대한 정사영은 유일하므로 $AG=AH$이다.

**$GA$와 $HA$는 같은 핵을 갖는 정사영이다.** 둘 다 멱등이고, 네 번째 Penrose 조건에 의해 자기수반이다. 또한 $\ker(GA)=\ker(HA)=\ker A$이다. 정사영 $P$는 임의의 $x$를 $Px\in\text{im}P$와 $x-Px\in\ker P$로 직교분해하므로 $\text{im}P=(\ker P)^\perp$이다. 따라서 $GA$와 $HA$의 상은 모두 $(\ker A)^\perp$이고, 정사영의 유일성에 의해 $GA=HA$이다.

이제 $GAG=G$에서 시작하여 방금 얻은 두 등식을 차례로 사용하면

$$
G=G(AG)=G(AH)=(GA)H=(HA)H=HAH=H
$$

이다. 두 번째 등식에서는 $AG=AH$를, 네 번째 등식에서는 $GA=HA$를 사용했다. 마지막 등식은 $H$의 두 번째 Penrose 조건이다. 따라서 네 조건을 만족하는 행렬은 유일하다. $\square$

이 증명에서 두 정사영의 역할도 드러난다. **$AA^+$는 출력공간 $F^m$을 $\text{im}A$로 정사영하고, $A^+A$는 입력공간 $F^n$을 $(\ker A)^\perp$로 정사영한다.** 따라서 임의의 $b\in F^m$에 대해 $A(A^+b)$는 $b$를 $A$의 열공간에 정사영한 벡터다.

**따름정리 (공식과 최소노름해).** SVD에서 $A^*A=V_r\Sigma_r^2 V_r^*$이고 $AA^*=U_r\Sigma_r^2 U_r^*$이므로

$$A^+=(A^*A)^+A^*=A^*(AA^*)^+.$$

예를 들어 첫 곱을 전개하면 $V_r\Sigma_r^{-2}V_r^*V_r\Sigma_r U_r^*=V_r\Sigma_r^{-1}U_r^*$이다. 최대 열계수이면 첫 식에서 $(A^*A)^+$가 통상역이고, 최대 행계수이면 둘째 식에서 $(AA^*)^+$가 통상역이다. 두 정사영 $AA^+$와 $A^+A$의 계수는 모두 $r(A)$이다.

$AA^+b=P_{\text{im}A}b$이므로 $A^+b$는 최소제곱해다. 모든 최소제곱해는 같은 적합값을 갖고, 따라서 해집합은

$$
A^+b+\ker A =\{A^+b+(I-A^+A)z:z\in F^n\}
$$

이다. 마지막 식에서 $I-A^+A$는 $\ker A$로의 정사영이다. $A^+b$는 $V_r$의 열들의 선형결합이므로 $\ker A$에 직교한다. 따라서 $h\in\ker A$에 대해 $\|A^+b+h\|^2=\|A^+b\|^2+\|h\|^2$이며, 유일한 최소노름해는 $A^+b$다.

**일반화역으로 정사영 구하기.** $K=A^*A$와 $KGK=K$에 대해 $AGA^*=AA^+$이다. 이유를 확인하려면 먼저 $\text{im}K\subseteq\text{im}A^*$이고 두 공간의 차원은 정리 6.2에 의해 모두 $r(A)$임을 이용한다. 따라서 임의의 $b$에 대해 $A^*b=Kt$인 $t$가 존재한다. 이제

$$K(GA^*b)=KGKt=Kt=A^*b.$$

즉 $GA^*b$가 정규방정식의 해다. 04 정리 4.11에 의해 그 적합값 $AGA^*b$는 $P_{\text{im}A}b$이다. 특히 $G=K^+$가 가능하다. $G$는 $A^*A$의 일반화역이므로 크기는 $n\times n$이다.

**예제 6.7.** $A=\begin{pmatrix}1&1\\2&2\end{pmatrix}=uv^T$, $u=(1,2)^T$, $v=(1,1)^T$라 하자. 단위벡터 $u/\sqrt5$, $v/\sqrt2$를 택하면 특잇값은 $\sqrt{10}$이고

$$A^+=\frac1{10}\begin{pmatrix}1&2\\1&2\end{pmatrix},
\qquad AA^+=\frac15\begin{pmatrix}1&2\\2&4\end{pmatrix},
\qquad A^+A=\frac12\begin{pmatrix}1&1\\1&1\end{pmatrix}.$$

$b=(1,0)^T$에서 최소노름해는 $(1/10,1/10)^T$이고, 모든 해는 여기에 $t(1,-1)^T$ ($t\in\mathbb R$)를 더한 것이다. 적합값은 $(1/5,2/5)^T$이고 잔차 $(4/5,-2/5)^T$의 $u$와의 내적은 $4/5-4/5=0$이다.

### 6.5.1. 계수분해로 구하는 의사역행렬

**정리 6.11.** $A=CR$이 02 §8.3의 계수분해라고 하자. 즉 $r=r(A)>0$, $C\in F^{m\times r}$의 열과 $R\in F^{r\times n}$의 행이 각각 독립이다. 그러면

$$A^+=R^+C^+=R^*(RR^*)^{-1}(C^*C)^{-1}C^*.$$

**증명.** 최대계수 공식에서 $C^+C=I_r$이고 $RR^+=I_r$이다. $G=R^+C^+$로 두면

$$AG=C(RR^+)C^+=CC^+,\qquad GA=R^+(C^+C)R=R^+R.$$

두 곱은 각각 자기수반이다. 또
$$AGA=CC^+CR=CR=A,\qquad GAG=R^+RR^+C^+=R^+C^+=G.$$

따라서 네 조건이 모두 성립하며 정리 6.10의 유일성에 의해 $G=A^+$이다. $\square$

02의 정확한 계수분해가 이미 주어져 있다면, 위 공식으로 $r\times r$인 두 Gram 선형계를 사용해 같은 해를 구할 수 있다. 예를 들어 6.7의 행렬에서 $C=(1,2)^T$, $R=(1,1)$로 두면 $C^*C=5$, $RR^*=2$이므로 $A^+=R^*C^*/10$이다. 일반 곱에는 이 역순 공식이 자동으로 성립하지 않는다. 예를 들어 $C=\text{diag}(1,2)$, $R=(1,1)^T$이면 $(CR)^+=(1,2)/5$이지만 $R^+C^+=(1/2,1/4)$이다. 위 정리에서는 두 최대계수 조건으로 중간의 $I_r$ 두 개를 얻었다.

**작은 특잇값과 최소제곱해의 민감도.** compact SVD에 의해

$$A^+b=\sum_{i=1}^r\frac{u_i^*b}{\sigma_i}v_i.$$

따라서 $b$에 $\delta b=\varepsilon u_i$가 더해지면 최소노름해는 정확히 $(\varepsilon/\sigma_i)v_i$만큼 변한다. 특히 $r>0$이면 $\|A^+\|_2=1/\sigma_r$이다. 허용오차 $\tau$를 주고 $A_{k_\tau}$의 의사역행렬을 사용하면 유지한 방향에서만 역수를 취한다. 예를 들어 $A=\text{diag}(1,10^{-8})$, $\delta b=(0,10^{-8})^T$이면 통상역에 의한 해의 변화는 $(0,1)^T$이다. $\tau=10^{-6}$에서 절단한 행렬은 $\text{diag}(1,0)$이고 그 의사역행렬을 사용하면 이 교란에 대한 해의 변화는 $0$이다. 절단은 원래 문제에서 작은 특잇값이 담당하던 방향의 적합도 함께 제거한다.

## 6.6. 행렬부등식

### 6.6.1. Rayleigh 몫과 최소최대 정리

$A=A^*$에 대해 $R_A(x)=x^*Ax/(x^*x)$ ($x\ne0$)라 한다. 정규직교 고유기저에서 $x=\sum_i c_iq_i$이면 $R_A(x)=\sum_i\lambda_i|c_i|^2/\sum_i|c_i|^2$이다. 따라서 이 값은 최소·최대 고윳값 사이에 있고, 양 끝은 각각 대응 고유공간의 비영벡터에서 달성된다. 한쪽 끝을 달성하려면 그 끝과 다른 고윳값에 대응하는 가중치가 모두 $0$이어야 한다. $B\succ0$에서 $z=B^{1/2}x$로 두면

$$\frac{x^*Ax}{x^*Bx}=\frac{z^*(B^{-1/2}AB^{-1/2})z}{z^*z}.$$

$B^{1/2}$가 가역이므로 두 몫의 극값이 같다. 가운데 행렬은 자기수반이고 $B^{1/2}(B^{-1}A)B^{-1/2}$이므로 $B^{-1}A$와 닮음이다.

**정리 6.12 (Courant–Fischer).** $\lambda_1\ge\cdots\ge\lambda_n$이면

$$
\lambda_k
=\max_{\dim S=k}\min_{x\in S\setminus\{0\}}R_A(x)
=\min_{\dim T=n-k+1}\max_{x\in T\setminus\{0\}}R_A(x).
$$

**증명.** 각 부분공간 내부의 극값은 단위구면 위의 연속함수의 극값이므로 존재한다. $S_0=\text{span}(q_1,\ldots,q_k)$에서는 모든 Rayleigh 몫이 $\lambda_k$ 이상이고 $q_k$에서 $\lambda_k$이다. 임의의 $k$차원 $S$는 $T_0=\text{span}(q_k,\ldots,q_n)$과 비영벡터를 공유한다. 차원 합이 $n+1$이기 때문이다. 그 벡터의 몫은 $\lambda_k$ 이하이므로 $S$에서의 최솟값도 $\lambda_k$ 이하이다. 따라서 첫 등식이 성립한다. 마찬가지로 $T_0$에서는 최댓값이 $\lambda_k$이고, 임의의 $(n-k+1)$차원 $T$는 $S_0$와 비영벡터를 공유한다. 그 벡터의 몫은 $\lambda_k$ 이상이므로 $T$에서의 최댓값도 $\lambda_k$ 이상이다. 두 번째 등식이 성립한다. $\square$

**Loewner 순서.** $A\preceq B$는 $B-A\succeq0$이라는 뜻이다. 임의의 $x\ne0$에서 $R_A(x)\le R_B(x)$이므로 6.10의 각 부분공간에서 최솟값을 비교하고 다시 최댓값을 취하면 $\lambda_k(A)\le\lambda_k(B)$이다. $B-A\succ0$이면 $c=\lambda_{\min}(B-A)>0$으로 $A+cI\preceq B$를 얻으므로 $\lambda_k(A)+c\le\lambda_k(B)$이다.

$0\prec A\preceq B$이면 $C=A^{-1/2}BA^{-1/2}\succeq I$이다. $C$의 고윳값은 모두 $1$ 이상이므로 역수에 해당하는 $C^{-1}$의 고윳값은 모두 $1$ 이하이다. 따라서 $C^{-1}\preceq I$에 $A^{-1/2}$로 합동을 취하면

$$B^{-1}=A^{-1/2}C^{-1}A^{-1/2}\preceq A^{-1}.$$

이는 공분산행렬과 그 역인 정밀도행렬을 비교할 때 쓰인다.

$A,B\succ0$이면 $AB$는 $B^{1/2}AB^{1/2}$와 닮음이다. 실제로 $B^{1/2}(AB)B^{-1/2}=B^{1/2}AB^{1/2}$이다. 이 행렬은 양의 정부호이므로 $AB$의 고윳값은 양의 실수다. $A$의 극단 고윳값으로 $A$를 위아래에서 묶고 $B^{1/2}$로 합동을 취하면

$$
\lambda_{\min}(A)B\preceq B^{1/2}AB^{1/2}\preceq\lambda_{\max}(A)B.
$$

따라서 모든 고윳값은 $\lambda_{\min}(A)\lambda_{\min}(B)$와 $\lambda_{\max}(A)\lambda_{\max}(B)$ 사이에 있다.

### 6.6.2. Cauchy–Schwarz, Hadamard와 Schur 곱

같은 크기의 행렬에 대해 $\text{tr}(A^*B)=\sum_{ij}\bar a_{ij}b_{ij}$는 성분을 모은 벡터의 표준내적이므로

$$|\text{tr}(A^*B)|^2\le\|A\|_{\mathrm F}^2\|B\|_{\mathrm F}^2.$$

등호 조건은 성분을 모은 두 벡터가 선형종속인 것이다. 또한 $M\succ0$이면 $M^{1/2}u$와 $M^{-1/2}v$의 내적은 $u^*v$이므로

$$|u^*v|^2\le(u^*Mu)(v^*M^{-1}v).$$

등호 조건은 두 변환 벡터가 선형종속인 것이다. 둘 다 비영이면 $M^{1/2}u=c M^{-1/2}v$에 $M^{1/2}$를 곱해 $Mu=cv$로 쓸 수 있다.

**Hadamard 부등식.** $A\succeq0$이면 $\det A\le\prod_i a_{ii}$이다. $A=G^*G$라 두고 $g_i$를 $G$의 열이라 하자. 열이 독립이면 $G=QR$에서 $G^*G=R^*R$이므로 $\det A=\prod_i|r_{ii}|^2$이다. $r_{ii}$는 $g_i$를 앞 열들의 생성공간에 정사영하고 남은 잔차의 노름이므로 $|r_{ii}|^2\le\|g_i\|^2=a_{ii}$이다. 이 경우 모든 인수가 양수이므로 곱의 등호는 모든 비교에서 등호가 성립할 때이고, 그 조건은 $g_i$가 앞 열 전체에 직교하는 것이다. 즉 $A$가 대각행렬이다. 열이 종속이면 $\det A=0$이고, 이 경우 등호는 적어도 하나의 $a_{ii}=0$일 때 성립한다. 예를 들어

$$A=\begin{pmatrix}1&1&0\\1&1&0\\0&0&0\end{pmatrix}$$
는 첫 두 열에 해당하는 Gram 벡터를 같은 단위벡터로, 마지막을 영벡터로 택하면 얻는 양의 준정부호행렬이다. 행렬식과 대각곱이 둘 다 $0$이다.

**Schur 곱 정리.** 같은 크기의 $A,B\succeq0$에 대해 성분별 곱 $(A\circ B)_{ij}=a_{ij}b_{ij}$도 양의 준정부호다. $A,B$가 각각 벡터 목록 $(g_i)$, $(h_i)$의 Gram 행렬이면

$$
(g_i\otimes h_i)^*(g_j\otimes h_j)
=\sum_{k,\ell}\bar g_{ki}\bar h_{\ell i}g_{kj}h_{\ell j}
=(g_i^*g_j)(h_i^*h_j)
=a_{ij}b_{ij}.
$$

따라서 $A\circ B$ 역시 Gram 행렬이다. 예를 들어 공분산행렬 $A$의 각 성분에 가중치 행렬 $B\succeq0$의 대응 성분을 곱하면 준정부호성이 보존된다.

### 6.6.3. Minkowski 행렬식 부등식

**정리 6.13.** 같은 크기의 $A,B\succeq0$에 대해

$$\det(A+B)^{1/n}\ge\det A^{1/n}+\det B^{1/n}.$$

**증명.** 먼저 $A,B\succ0$이라 하자. $C=A^{-1/2}BA^{-1/2}$의 고윳값을 $\lambda_1,\ldots,\lambda_n>0$, 기하평균을 $g$라 한다. $k$개씩 고른 모든 곱 $\prod_{i\in J}\lambda_i$에서 각 $\lambda_i$는 $\binom{n-1}{k-1}$회씩 나타난다. 따라서 $1\le k\le n$에서 이 곱들의 기하평균은

$$
\left(\prod_i\lambda_i\right)^{\binom{n-1}{k-1}/\binom nk}=g^k.
$$

산술·기하평균 부등식을 적용하고 $k=0$인 항 $1$도 포함하면

$$
\det(I+C)=\prod_i(1+\lambda_i)\ge\sum_{k=0}^n\binom nk g^k=(1+g)^n.
$$

$\det(A+B)=\det A\,\det(I+C)$이고 $g=(\det B/\det A)^{1/n}$이므로 결론을 얻는다. 일반적인 $A,B\succeq0$에는 각각 $\varepsilon I$를 더한 행렬에 적용하고 $\varepsilon\downarrow0$으로 보낸다. 행렬식은 원소의 다항식이고 음이 아닌 실수에서 $n$제곱근은 연속이다. $\square$

두 행렬이 양의 정부호일 때 등호가 성립하려면 특히 $k=1$의 산술·기하평균 부등식에서 등호가 성립해야 하므로 $\lambda_i$가 모두 같다. 이때 $C=cI$, 즉 $B=cA$이고 이 경우 실제로 등호가 성립한다. 한 행렬만 양의 정부호이고 다른 행렬이 특이면, 예를 들어 $A\succ0$이고 $B$가 특이할 때 우변은 $\det A^{1/n}$이다. $C\succeq0$에서 $\prod_i(1+\lambda_i)=1$일 조건은 모든 $\lambda_i=0$, 즉 $B=0$이다. 둘 다 특이하면 우변이 $0$이므로 등호일 조건은 $A+B$가 특이한 것이다. 이는 $\ker A\cap\ker B$가 비영일 조건과 같다. 실제로 $(A+B)x=0$이면 두 비음수 이차형식의 합이 $0$이므로 각각 $0$이고, 제곱근을 적용하면 $Ax=Bx=0$이다. 역으로 두 핵의 공통 벡터는 합의 핵에 속한다.

## 연습문제와 풀이

**문제 1. Gram 행렬과 Hadamard 등호.** $X=(1,1,0)$일 때 두 Gram 행렬의 정부호성과 계수를 판정하라. 또한 $X^*X$가 Hadamard 부등식에서 등호를 만족하는지 확인하라.

**풀이.** $XX^*=(2)$는 양의 정부호이고, $X^*X=\begin{pmatrix}1&1&0\\1&1&0\\0&0&0\end{pmatrix}$은 양의 준정부호이며 $(1,-1,0)^T$가 핵에 속한다. 두 계수는 모두 $r(X)=1$이다. $X^*X$의 행렬식은 $0$이고 대각곱도 $0$이므로 등호다.

**문제 2. 의사역행렬과 두 정사영.** $A=\begin{pmatrix}1&2\\0&0\\0&0\end{pmatrix}$의 $A^+$를 SVD로 구하고 $AA^+, A^+A$의 상과 계수를 구하라.

**풀이.** $A=e_1(1,2)$이므로 compact SVD의 인수는 $U_1=e_1\in\mathbb R^3$, $V_1=(1,2)^T/\sqrt5$, $\Sigma_1=(\sqrt5)$이다. 따라서

$$
A^+=\frac15\begin{pmatrix}1&0&0\\2&0&0\end{pmatrix},\qquad
AA^+=\text{diag}(1,0,0),\qquad
A^+A=\frac15\begin{pmatrix}1&2\\2&4\end{pmatrix}.
$$

두 정사영의 상은 각각 $\text{span}((1,0,0)^T)$와 $\text{span}((1,2)^T)$이므로 두 계수는 $1$이다.

**문제 3. 합동과 관성.** $A=\text{diag}(2,-3,0)$에 대해 가역 대각행렬 $C$를 골라 $C^TAC=\text{diag}(1,-1,0)$으로 만들고 관성을 확인하라.

**풀이.** $C=\text{diag}(1/\sqrt2,1/\sqrt3,1)$로 두면 대각곱은 $(2/2,-3/3,0)=(1,-1,0)$이다. 두 행렬의 양·음·영 고윳값 개수는 모두 $(1,1,1)$이다.

## 참고문헌

- Sheldon Axler, *Linear Algebra Done Right*, 4판, 7장 및 9장 (양의 연산자, 특잇값 분해, 이차형식). [공개 교재](https://link.springer.com/book/10.1007/978-3-031-41026-0)
- Nicholas Hu, *The singular value decomposition* (특잇값 분해, 저계수 근사). [UCLA 강의 노트](https://www.math.ucla.edu/~njhu/notes/nla/eig/svd/)

- Christophe Giraud, *Mathematics for Artificial Intelligence*, 특잇값의 섭동 부등식. [강의 노트](https://www.imo.universite-paris-saclay.fr/~christophe.giraud/Orsay/MIA.pdf)
