# 06. 정부호성, 행렬분해와 일반화역행렬

04에서는 직교분해와 최소제곱을, 05에서는 자기수반행렬의 스펙트럼 분해를 다루었다. 이 장에서는 이차형식의 부호를 판정하고, 삼각분해와 특잇값 분해를 이용해 선형계·최소제곱·저계수 근사 문제를 푼다.

$F=\mathbb R$ 또는 $\mathbb C$이고, 벡터는 열벡터다. $A^*=\overline A^{\,T}$이며 표준내적은 $\langle u,v\rangle=u^*v$이다. 벡터 노름 $\|x\|$는 이 내적이 유도하는 노름이다. $r(A)$는 계수, $\operatorname{im}A$는 열공간이다. 복소 행렬에서 행공간에 대응하는 열벡터 공간은 $\operatorname{im}A^*$로 표시한다.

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

**정의 6.1.** $A=A^*$에 대해 모든 $x\ne0$에서 $q_A(x)>0$이면 양의 정부호($A\succ0$), 모든 $x$에서 $q_A(x)\ge0$이면 양의 준정부호($A\succeq0$)라 한다. $-A$가 각각 양의 정부호 또는 양의 준정부호이면 음의 정부호 또는 음의 준정부호다. $q_A$가 양수와 음수를 모두 취하면 부정치다.

**정리 6.1.** $A\succ0$일 필요충분조건은 모든 고윳값이 양수인 것이다. $A\succeq0$일 필요충분조건은 모든 고윳값이 음이 아닌 것이다.

**증명.** 05의 스펙트럼 정리에 의해 $A=Q\operatorname{diag}(\lambda_i)Q^*$이다. $z=Q^*x$로 두면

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

첨자 집합 $J$에 대해 $A[J,J]$는 같은 첨자의 행·열을 고른 **주부분행렬**, 그 행렬식은 **주행렬식**이다. $J=\{1,\ldots,k\}$로 고른 행렬을 $A_k$, 그 행렬식을 $D_k$라 한다. $D_k$는 **선도 주행렬식**이다.

**정리 6.3 (Sylvester 판정과 준정부호 판정).** 자기수반행렬 $A$에 대해 다음이 성립한다.

| 성질 | 필요충분조건 |
|---|---|
| 양의 정부호 | 모든 $k$에서 $D_k>0$ |
| 음의 정부호 | 모든 $k$에서 $(-1)^k D_k>0$ |
| 양의 준정부호 | 모든 비어 있지 않은 $J$에서 $\det A[J,J]\ge0$ |
| 음의 준정부호 | 모든 비어 있지 않은 $J$에서 $(-1)^{|J|}\det A[J,J]\ge0$ |

**증명.** $A\succ0$이면 $A_k$의 이차형식은 $x$의 뒤쪽 좌표를 $0$으로 두어 얻는 제한이므로 양의 정부호다. 따라서 $D_k$는 양의 고윳값들의 곱이다.

역으로 모든 $D_k>0$이라 하자. 크기 $1$에서는 첫 원소가 양수이므로 성립한다. 크기 $n>1$에서

$$A=\begin{pmatrix}a&b^*\\b&C\end{pmatrix},\qquad a=D_1>0,\qquad S=C-bb^*/a$$

로 놓는다. $S_j$를 $S$의 $j$차 선도 주부분행렬이라 하면, $A_{j+1}$의 왼쪽 아래 블록을 소거하여 $\det A_{j+1}=a\det S_j$를 얻는다. 구체적으로 $b_j$가 $b$의 첫 $j$개 좌표라면 왼쪽에서 곱하는 소거행렬은 $\begin{pmatrix}1&0\\-b_j/a&I_j\end{pmatrix}$이고 행렬식은 $1$이다. 따라서 모든 $\det S_j>0$이고 귀납가정으로 $S\succ0$이다. 임의의 $(t,z)\ne0$에 대해

$$
\begin{pmatrix}t\\z\end{pmatrix}^{\!*}A\begin{pmatrix}t\\z\end{pmatrix}
=a\left|t+\frac{b^*z}{a}\right|^2+z^*Sz.
$$

$z\ne0$이면 마지막 항이 양수이고, $z=0$이면 $t\ne0$이어서 첫 항이 양수다.

$A\succeq0$이면 모든 주부분행렬에 그 부호가 유지되므로 주행렬식은 음이 아니다. 역으로 모든 주행렬식이 음이 아니라고 하자. 각 $\varepsilon>0$과 선도 블록 $A_k$에 대해

$$
\det(A_k+\varepsilon I_k)
=\sum_{J\subseteq\{1,\ldots,k\}}\varepsilon^{k-|J|}\det A[J,J]>0.
$$

이 식은 각 열을 $A_k$의 열과 $\varepsilon e_j$의 합으로 써서 행렬식을 전개하면 얻는다. $\varepsilon e_j$를 고른 열의 행은 같은 첨자에 고정되므로 나머지 행과 열에서 주행렬식이 남는다. 빈 $J$의 항이 $\varepsilon^k>0$이고 다른 항들은 음이 아니다. 따라서 $A+\varepsilon I\succ0$이며, 고정한 $x$에 대해 $\varepsilon\downarrow0$으로 보내면 $x^*Ax\ge0$이다. 음의 경우는 $-A$에 각각 적용한다. $\square$

**예제 6.1.** $\begin{pmatrix}2&1\\1&3\end{pmatrix}$는 $D_1=2,D_2=5$이므로 양의 정부호다. $\operatorname{diag}(0,-1)$은 두 선도 주행렬식이 모두 $0$인데, $\{2\}$의 주행렬식이 $-1$이므로 양의 준정부호 조건을 위배한다. 또한 $\det(-I_2)=1$이지만 $-I_2$는 음의 정부호다. 행렬식 하나를 이용하면 이 두 정부호를 구별할 수 없다.

### 6.1.3. 합동과 Sylvester 관성법칙

$B=C^*AC$이면 $x^*Bx=(Cx)^*A(Cx)$이다. $A\succeq0$이면 $B\succeq0$이고, $A\succ0$이면 $B\succ0$일 조건은 $C$의 열이 독립인 것이다. 실제로 $x\ne0$인 경우 오른쪽이 양수일 조건은 $Cx\ne0$이다.

**정리 6.4 (관성법칙).** 가역 $C$에 대한 합동 $C^*AC$는 $A=A^*$의 양·음·영 고윳값의 개수를 중복도까지 보존한다.

**증명.** $E_+$를 양의 고윳값에 해당하는 공간의 합, $E_{\le0}$를 나머지 고유공간의 합으로 둔다. 스펙트럼 정리에 의해 $q_A$는 $E_+$의 모든 비영벡터에서 양수다. 어느 부분공간 $S$의 차원이 $\dim E_+$보다 크면

$$\dim(S\cap E_{\le0})\ge\dim S+\dim E_{\le0}-n>0$$

이므로 $S$에는 $q_A(x)\le0$인 비영벡터가 있다. 따라서 $\dim E_+$는 $q_A$가 양의 정부호인 부분공간의 최대 차원이다. 가역 $C$는 $B$의 그러한 부분공간 $S$를 $A$의 그러한 공간 $CS$로 보내며 $C^{-1}$이 역대응을 준다. 그러므로 양의 개수가 보존된다. $-A$에 같은 논리를 적용하면 음의 개수도 보존된다. 전체 차원에서 두 개수를 빼면 영의 개수도 같다. $\square$

고윳값의 구체적인 값은 합동에서 달라질 수 있다. 예를 들어 $A=I$, $C=2I$이면 $C^*AC=4I$이다.

## 6.2. 제곱근과 삼각분해

### 6.2.1. 자기수반 제곱근

$H^2=A$를 만족하는 정사각행렬 $H$를 $A$의 제곱근이라 한다. $A\succeq0$의 스펙트럼 분해 $A=Q\Lambda Q^*$에서

$$A^{1/2}=Q\operatorname{diag}(\sqrt{\lambda_i})Q^*$$

로 두면 $A^{1/2}\succeq0$이며 $Q^*Q=I$에 의해 $(A^{1/2})^2=A$다. 이 조건을 만족하는 양의 준정부호 제곱근은 유일하다. 실제로 $H^2=A$이면 $HA=AH$이므로 $H$는 각 $E_\lambda(A)$를 보존한다. 그 공간에서 $H$의 제한은 자기수반 양의 준정부호이고 제곱은 $\lambda I$이다. 제한을 대각화하면 고윳값은 모두 $\sqrt{\lambda}$이므로 그 제한 자체가 $\sqrt{\lambda}I$이다. 따라서 각 고유공간에서 $H$가 유일하게 정해진다. $I$에는 $-I$처럼 양의 준정부호 조건을 만족하지 않는 제곱근도 있다. 실수 $1\times1$ 행렬 $(-1)$에는 실수 제곱근이 없다.

$A\succ0$이면 고윳값의 양의 실수 거듭제곱을 이용해 $A^\alpha=Q\operatorname{diag}(\lambda_i^\alpha)Q^*$를 정의한다. 특히 $(A^{1/2})^{-1}=(A^{-1})^{1/2}$, $\det A^{1/2}=\sqrt{\det A}$이다. 같은 방식으로 $\log A=Q\operatorname{diag}(\log\lambda_i)Q^*$이다.

**Newton 반복.** $X_0=I$, $X_{j+1}=(X_j+X_j^{-1}A)/2$에서 $A\succ0$라 하자. 귀납적으로 $A$의 고유기저에서 모든 $X_j$가 양의 대각행렬임을 보인다. 그 대각에서 각 $\lambda>0$에 대응하는 수는 $s_0=1$, $s_{j+1}=(s_j+\lambda/s_j)/2>0$이다. 또한

$$s_{j+1}-\sqrt\lambda=\frac{(s_j-\sqrt\lambda)^2}{2s_j}.$$

따라서 첫 단계 이후 $s_j\ge\sqrt\lambda$이고, 이때 $\lambda/s_j\le s_j$라서 수열은 감소한다. 양의 극한 $s$는 $s=(s+\lambda/s)/2$를 만족하므로 $s=\sqrt\lambda$이다. 따라서 $X_j\to A^{1/2}$이다.

### 6.2.2. LU, LDU와 $LDL^*$

**정리 6.5.** 가역 정사각행렬 $A$에 대해 $A=LU$인 분해에서 $L$을 단위 하삼각, $U$를 상삼각으로 요구하면, 분해가 존재할 조건은 모든 선도 주행렬식이 비영인 것이다. 존재할 때 유일하다.

**증명.** 분해가 있으면 $A_k=L_kU_k$이다. 첫 $k$행에 있는 $L$의 $k$열 이후 성분이 모두 $0$이기 때문이다. $U$는 가역이므로 대각성분이 모두 비영이고, $D_k=\prod_{i=1}^ku_{ii}\ne0$이다.

역으로 첫 원소 $a=D_1\ne0$이고, 블록 곱으로

$$
\begin{pmatrix}a&b\\c&D\end{pmatrix}
=
\begin{pmatrix}1&0\\c/a&I\end{pmatrix}
\begin{pmatrix}a&b\\0&D-cb/a\end{pmatrix}
$$

이다. 아래 오른쪽 블록의 선도 주행렬식은 앞 절의 소거 계산으로 $D_{j+1}/a\ne0$이다. 크기 $1$에서 시작하는 귀납법으로 그 블록을 $L_2U_2$로 분해한다. 위 곱의 두 번째 인수에서 $\operatorname{diag}(1,L_2)$를 왼쪽으로 분리하면 원하는 $LU$를 얻는다. 두 분해 $L_1U_1=L_2U_2$가 있으면 $L_2^{-1}L_1=U_2U_1^{-1}$이다. 이 행렬은 단위 하삼각인 동시에 상삼각이므로 $I$이다. $\square$

예를 들어 $A=\begin{pmatrix}0&1\\1&0\end{pmatrix}$는 가역이지만 $D_1=0$이다. 두 행을 교환하는 순열행렬 $P=A$에 대해 $PA=I$가 되므로 행 교환을 사용하면 분해된다.

**행 교환을 포함한 분해.** 정사각행렬에서 $PA=LU$는 특이한 경우에도 구성할 수 있다. 귀납적으로 첫 열이 영이면 행 교환 없이 첫 열 아래의 소거계수를 모두 $0$으로 둔다. 첫 열이 비영이면 비영 성분 하나를 첫 행으로 옮긴 뒤 그 아래를 소거한다. 어느 경우든 첫 순열을 $P_1$이라 하면

$$P_1A=\begin{pmatrix}1&0\\\ell&I\end{pmatrix}\begin{pmatrix}a&b\\0&S\end{pmatrix}.$$

첫 열이 영인 경우 $a=0,\ell=0$으로 둔다. 크기가 하나 작은 $S$에서 $P_2S=L_2U_2$를 구성한다. 그러면

$$
\operatorname{diag}(1,P_2)P_1 A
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

**LDU와 $LDL^*$.** 가역 $A$의 비피벗 $LU$에서 $D=\operatorname{diag}(u_{ii})$로 두고 $U=D T$로 쓰면 $T$는 단위 상삼각이다. $A=LDT$의 유일성은 $LU$의 유일성과 $D$가 $U$의 대각으로 결정된다는 사실에서 따른다. $A=A^*$이면 $A=T^*D^*L^*$도 같은 형식의 분해다. 유일성에 의해 $T=L^*$, $D=D^*$이며 $A=LDL^*$이다. 특히 $A\succ0$이면 $D=L^{-1}A(L^*)^{-1}\succ0$이므로 대각이 양수다. 부정치행렬에서 대각 피벗이 막히면 $2\times2$ 블록을 사용할 수 있다. 예를 들어 교환행렬 $\begin{pmatrix}0&1\\1&0\end{pmatrix}$는 어느 순서로 동시에 행과 열을 바꿔도 첫 대각 피벗이 $0$이다.

### 6.2.3. Cholesky 분해

**정리 6.6.** $A\succ0$이면 $A=LL^*$인 하삼각행렬 $L$이 존재하며, 대각성분을 양의 실수로 요구하면 유일하다.

**증명.** 앞 절의 $A=L_0DL_0^*$에서 $L=L_0D^{1/2}$로 놓으면 존재한다. 역으로 이러한 $L$이 주어지면 양의 대각행렬 $E=\operatorname{diag}(\ell_{ii})$에 대해 $L_0=LE^{-1}$은 단위 하삼각이고 $A=L_0E^2L_0^*$이다. $LDU$의 유일성으로 $L_0,E^2$가 결정되며 $E$는 양의 대각 제곱근이므로 유일하다. $\square$

**선형계와 로그행렬식.** $A=LL^*$이면 $Ax=b$는 $Lz=b$와 $L^*x=z$를 전진대입·후진대입으로 풀어 계산한다. 또한 $\det L=\prod_i\ell_{ii}>0$이고 $\det L^*=\overline{\det L}$이므로

$$\det A=\prod_i\ell_{ii}^2,\qquad \log\det A=2\sum_i\log\ell_{ii}.$$

아래 예제 6.3에서는 $\log\det A=2(\log2+\log\sqrt2)=\log8$이다. 08의 가우스 모형에서 공분산행렬의 로그행렬식을 계산할 때 이 식을 쓸 수 있다.

원소별로 $a_{ij}=\sum_{k\le\min(i,j)}\ell_{ik}\overline{\ell_{jk}}$이다. $j$번째 열을 구할 때 이미 계산한 $k<j$인 항을 이동하면

$$
\ell_{jj}=\sqrt{a_{jj}-\sum_{k<j}|\ell_{jk}|^2},
\qquad
\ell_{ij}=\frac{a_{ij}-\sum_{k<j}\ell_{ik}\overline{\ell_{jk}}}{\ell_{jj}}\quad(i>j).
$$

양의 정부호에서 분해가 존재하고 $\ell_{jj}>0$임을 증명했으므로, 정확한 산술에서 근호 안과 분모가 모두 양수다.

**예제 6.3.** $A=\begin{pmatrix}4&2\\2&3\end{pmatrix}$에서 $\ell_{11}=2$, $\ell_{21}=2/2=1$, $\ell_{22}=\sqrt{3-1}=\sqrt2$이다. 따라서

$$L=\begin{pmatrix}2&0\\1&\sqrt2\end{pmatrix},\qquad LL^T=A.$$

이 $L$은 삼각인수다. 직접 곱하면 $(L^2)_{12}=0$인데 $a_{12}=2$이므로 $L^2=A$를 만족하지 않는다. 실수 확률벡터 $z$의 공분산이 $I$라면 $Lz$의 공분산은 $LIL^T=A$이다.

특이한 양의 준정부호행렬에서도 비음수 대각을 갖는 하삼각인수를 구성할 수 있다. 첫 피벗 $a>0$이면 완전제곱 공식에 $t=-b^*z/a$를 대입해 Schur 보완이 양의 준정부호임을 확인하고 그 블록에 귀납을 적용한다. $a=0$이면 $A=G^*G$에서 첫 열의 노름 제곱이 $a=0$이므로 그 열은 $0$이다. 따라서 $A$의 첫 행과 열이 $0$이고, 나머지 블록의 인수를 구해 첫 행과 열에 $0$을 붙이면 된다. 대각에 $0$을 허용한 분해는 여러 개일 수 있다. 예를 들어

$$
\begin{pmatrix}0&0\\s&t\end{pmatrix}
\begin{pmatrix}0&s\\0&t\end{pmatrix}
=\operatorname{diag}(0,1)
\quad(s,t\in\mathbb R,\ s^2+t^2=1,\ t\ge0).
$$

### 6.2.4. 축소 QR과 최소제곱

$A\in F^{m\times n}$의 열이 독립이면 04의 Gram–Schmidt에서 $A=QR$을 얻는다. $Q\in F^{m\times n}$의 열은 정규직교하므로 $(Q^*Q)_{ij}=q_i^*q_j=\delta_{ij}$이다. $R\in F^{n\times n}$은 상삼각이고 $r_{ii}$는 정규화 전 직교 잔차의 양의 노름이다. 따라서 $R$이 가역이고 $\operatorname{Col}A=\operatorname{Col}Q$이다. $QQ^*$는 그 공간으로의 정사영이다.

$b$에서 그 정사영을 빼면 $b_\perp=(I-QQ^*)b\perp\operatorname{Col}Q$이다. 따라서

$$
Ax-b=Q(Rx-Q^*b)-b_\perp,\qquad
\|Ax-b\|^2=\|Rx-Q^*b\|^2+\|b_\perp\|^2.
$$

두 항의 직교성과 $\|Qz\|^2=z^*Q^*Qz=\|z\|^2$를 사용했다. 첫 항을 $0$으로 만드는 유일한 해는 $Rx=Q^*b$를 후진대입해 구하며, 적합값은 $QQ^*b$이다.

일반 $m\times n$ 행렬에서는 완전 QR $A=Q_f R_f$를 쓸 수 있다. $Q_f$는 $m\times m$ 유니터리, $R_f$는 $m\times n$ 위 사다리꼴($i>j$이면 $(R_f)_{ij}=0$)이다. 처음 $\min(m,n)$개의 단계에서 이미 선택한 정규직교벡터들에 대한 잔차를 구해, 비영이면 정규화하고 영이면 기존 벡터들의 직교여공간에서 임의의 단위벡터를 하나 고른다. 그러면 $j$번째 열은 항상 첫 $j$개의 선택된 벡터가 생성하는 공간에 속한다. 마지막에 기저를 확장하고 $R_f=Q_f^*A$로 두면 원하는 영 성분이 얻어진다. 열 독립일 때의 후진대입 공식은 $R$의 가역성을 이용한다. 정확한 산술에서는 고전 Gram–Schmidt와 수정 Gram–Schmidt가 같은 직교 잔차를 만든다. 이미 얻은 $q_i$가 정규직교라고 하고, 새 열 $a$에 대해 $z_0=a$, $z_i=z_{i-1}-q_i(q_i^*z_{i-1})$로 갱신하자. $z_{i-1}$에서 이미 뺀 벡터들은 모두 $q_i$에 직교하므로 $q_i^*z_{i-1}=q_i^*a$이다. 따라서 최종 잔차는 $a-\sum_iq_i(q_i^*a)$이다. 유한정밀도에서는 직교 관계에 반올림 오차가 생겨 두 계산이 달라질 수 있다. 수정 Gram–Schmidt는 각 내적을 갱신된 잔차에 대해 계산한다. Householder·Givens를 이용한 직교변환은 04 §4.3.2를 참조한다.

**예제 6.4.** 이하에서 같은 행렬로 분해법을 비교한다.

$$A=\begin{pmatrix}1&1\\0&1\\1&0\end{pmatrix},\qquad b=(1,0,0)^T.$$

첫 열을 $\sqrt2$로 나누고, 두 번째 열에서 첫 방향의 성분 $(1,0,1)^T/2$를 빼면 $(1/2,1,-1/2)^T$가 된다. 따라서

$$
Q=\begin{pmatrix}1/\sqrt2&1/\sqrt6\\0&2/\sqrt6\\1/\sqrt2&-1/\sqrt6\end{pmatrix},
\qquad R=\begin{pmatrix}\sqrt2&1/\sqrt2\\0&\sqrt{3/2}\end{pmatrix}.
$$

$Q^Tb=(1/\sqrt2,1/\sqrt6)^T$이므로 둘째 식에서 $x_2=1/3$, 첫째 식에서 $2x_1+x_2=1$이어서 $x_1=1/3$이다. 적합값은 $(2/3,1/3,1/3)^T$, 잔차는 $(1,-1,-1)^T/3$이다. 잔차와 두 열의 내적이 모두 $0$이다.

## 6.3. 특잇값 분해와 극분해

**정리 6.7 (SVD).** $A\in F^{m\times n}$, $s=\min(m,n)$라 하자. 유니터리 $U\in F^{m\times m}$, $V\in F^{n\times n}$와 직사각 대각행렬 $\Sigma\in\mathbb R^{m\times n}$가 존재하여

$$A=U\Sigma V^*,\qquad \sigma_1\ge\cdots\ge\sigma_s\ge0$$

이다. $\sigma_i$는 $\Sigma$의 대각성분이며 $A$의 특잇값이다.

**증명.** $A^*A$의 정규직교 고유기저 $v_1,\ldots,v_n$을 양의 고윳값이 먼저 오도록 배열한다. 정리 6.2에 의해 양의 고윳값은 중복도를 세어 $r=r(A)$개다. 이 값들을 $\sigma_i^2$라 하고 $i\le r$에서 $u_i=Av_i/\sigma_i$로 정의한다. 그러면

$$u_i^*u_j=\frac{v_i^*A^*Av_j}{\sigma_i\sigma_j}
=\frac{\sigma_j^2}{\sigma_i\sigma_j}\delta_{ij}=\delta_{ij}.$$

$i>r$이면 $\|Av_i\|^2=v_i^*A^*Av_i=0$이어서 $Av_i=0$이다. $u_1,\ldots,u_r$를 $F^m$의 정규직교기저로 확장한다. $U,V$에 각 기저를 열로 모으면 $AV$의 $i$번째 열은 $i\le r$에서 $\sigma_i u_i$, 그 밖에서는 $0$이다. 이 열들은 $U\Sigma$의 열들과 일치한다. 따라서 $AV=U\Sigma$에 $V^*$를 오른쪽에서 곱하면 된다. $\square$

| 형태 | 세 인수의 크기 | 포함하는 성분 |
|---|---|---|
| 완전 | $m\times m$, $m\times n$, $n\times n$ | 전체 기저 |
| economy | $m\times s$, $s\times s$, $s\times n$ | $s$개 대각성분 |
| compact | $m\times r$, $r\times r$, $r\times n$ | 양의 특잇값 $r$개 |
| 절단 | $m\times k$, $k\times k$, $k\times n$ | 앞의 $k$개 성분 |

문헌에서 reduced SVD의 뜻은 달라질 수 있으므로 인수의 차원을 함께 적는다. compact SVD에서

$$A=\sum_{i=1}^r \sigma_i u_i v_i^*,\qquad A^*u_i=\frac{A^*Av_i}{\sigma_i}=\sigma_i v_i.$$

$A^*A=V\Sigma^*\Sigma V^*$와 $AA^*=U\Sigma\Sigma^*U^*$를 얻으므로 양쪽의 비영 고윳값은 모두 $\sigma_i^2$다. $Ax=\sum_{i\le r}\sigma_i(v_i^*x)u_i$와 그 수반 공식을 이용하면 네 부분공간의 정규직교기저를 읽을 수 있다.

| 부분공간 | 기저 |
|---|---|
| $\operatorname{im}A$ | $u_1,\ldots,u_r$ |
| $\ker A^*$ | $u_{r+1},\ldots,u_m$ |
| $\operatorname{im}A^*$ | $v_1,\ldots,v_r$ |
| $\ker A$ | $v_{r+1},\ldots,v_n$ |

예를 들어 $\ker A$에 속하려면 독립인 $u_i$의 계수 $\sigma_i(v_i^*x)$가 모두 $0$이어야 한다. 즉 $V$ 좌표의 첫 $r$개가 $0$이다. $A$가 자기수반이면 고윳값 $\lambda_i$의 절댓값이 특잇값이며, 이는 $A^*A=A^2$에서 따른다. 양의 준정부호이면 $U=V$로 스펙트럼 분해와 일치시킬 수 있다. 정사각 $A$에서는 유니터리행렬의 행렬식 절댓값이 $1$이므로 $|\det A|=\prod_{i=1}^n\sigma_i$이다. 이 곱에는 영 특잇값도 포함한다.

**예제 6.5.** 예제 6.4의 $A$에 대해

$$A^TA=\begin{pmatrix}2&1\\1&2\end{pmatrix}.$$

특성다항식은 $(t-3)(t-1)$이다. 각 고유방정식에서 $x_1=x_2$와 $x_1=-x_2$를 얻으므로 $v_1=(1,1)^T/\sqrt2$, $v_2=(1,-1)^T/\sqrt2$이다. 따라서

$$
u_1=Av_1/\sqrt3=(2,1,1)^T/\sqrt6,\qquad
u_2=Av_2=(0,-1,1)^T/\sqrt2.
$$

$A^Tu_3=0$의 두 식은 $u_{31}+u_{33}=u_{31}+u_{32}=0$이므로 $u_3=(1,-1,-1)^T/\sqrt3$을 택할 수 있다. $U=[u_1\ u_2\ u_3]$, $V=[v_1\ v_2]$, $\Sigma=\begin{pmatrix}\sqrt3&0\\0&1\\0&0\end{pmatrix}$이다. $AV=[\sqrt3 u_1\ u_2]=U\Sigma$로 검산된다. 특잇값이 양수일 때 $u_i,v_i$에 같은 단위 절댓값의 스칼라를 곱해도 $u_iv_i^*$는 같다.

**극분해.** $H=(A^*A)^{1/2}=V_r\Sigma_r V_r^*$, $J=U_rV_r^*$로 두면

$$A=JH,\qquad J^*J=V_rV_r^*,\qquad JJ^*=U_rU_r^*.$$

첫 식은 $V_r^*V_r=I_r$를 곱에 적용하면 얻는다. $J$는 $\operatorname{im}A^*$에서 길이를 보존하고 $\ker A$에서는 $0$으로 작용한다. 이 성질을 갖는 사상을 부분등거리사상이라 한다. $J$는 $Hv_i=\sigma_i v_i$ ($i\le r$)에서 $Jv_i=Av_i/\sigma_i$로 결정되고, 나머지 $v_i$에서는 $0$으로 정해지므로 이 조건 아래 유일하다. 정사각 가역행렬에서는 $J$가 유니터리이며, 특이 정사각행렬에서도 $U V^*$를 사용해 유니터리 인수를 택할 수 있다. 이 확장에서는 핵 위의 작용을 선택할 수 있다.

## 6.4. 행렬 노름, 조건수와 저계수 근사

### 6.4.1. 노름과 조건수

$$
\|A\|_{\mathrm F}^2=\sum_{i,j}|a_{ij}|^2=\operatorname{tr}(A^*A)=\sum_i\sigma_i^2,\qquad
\|A\|_2=\max_{\|x\|=1}\|Ax\|=\sigma_1.
$$

Frobenius 노름은 성분을 한 벡터로 모은 유클리드 노름이다. 대각합 등식은 $A^*A$의 대각을 합한 결과이며, SVD에서 그 고윳값은 $\sigma_i^2$와 필요한 만큼의 $0$이다. 유도 노름은 $z=V^*x$에서 $\|Ax\|^2=\sum_{i\le r}\sigma_i^2|z_i|^2\le\sigma_1^2\|x\|^2$이고 최대는 $x=v_1$에서 달성된다. $A=0$이면 두 노름은 모두 $0$이다. 따라서 $\|A\|_2\le\|A\|_{\mathrm F}\le\sqrt{r(A)}\|A\|_2$이며, 두 노름 모두 수반과 좌우 유니터리 곱 아래 불변이다. 수반과 좌우 유니터리 곱은 SVD에서 유니터리 인수만 바꾸거나 위치를 교환하므로 특잇값을 보존한다.

$B=[b_1\ \cdots\ b_\ell]$에 대해 $\|AB\|_{\mathrm F}^2=\sum_j\|Ab_j\|^2\le\|A\|_2^2\|B\|_{\mathrm F}^2$이다. 또한 단위벡터 $x$에 대해 $\|ABx\|\le\|A\|_2\|B\|_2$이므로 $\|AB\|_2\le\|A\|_2\|B\|_2$이다.

최대 열계수 $A$에서 $\kappa_2(A)=\sigma_1/\sigma_n$을 정의한다. 정사각 가역행렬에서는 $\|A\|_2\|A^{-1}\|_2$와 같다. 예를 들어 $Ax=b$에서 $b$만 $b+\delta b$로 바뀌면 $\delta x=A^{-1}\delta b$이고, $b\ne0$이면

$$\frac{\|\delta x\|}{\|x\|}
\le \|A^{-1}\|_2\|A\|_2\,\frac{\|\delta b\|}{\|b\|}.$$

$\|\delta x\|\le\|A^{-1}\|_2\|\delta b\|$와 $\|b\|\le\|A\|_2\|x\|$를 결합한 결과다. $A^*A$의 고윳값은 $\sigma_i^2>0$이므로

$$\kappa_2(A^*A)=\kappa_2(A)^2.$$

예를 들어 $A=\operatorname{diag}(1,10^{-4})$이면 각각 $10^4$와 $10^8$이다. 정규방정식을 직접 구성하면 계수행렬의 조건수가 제곱된다. QR 최소제곱은 $A^*A$를 만들지 않고 $R$을 사용하며, $R^*R=A^*A$이므로 $\kappa_2(R)=\kappa_2(A)$이다.

**Schur 삼각화.** 복소 정사각행렬에는 $A=UTU^*$인 유니터리 $U$와 상삼각 $T$가 존재한다. 단위 고유벡터를 첫 기저벡터로 삼고 정규직교기저로 확장하면 행렬이 $\begin{pmatrix}\lambda&b\\0&A_1\end{pmatrix}$가 된다. 아래 블록을 유니터리로 삼각화하는 귀납법을 적용하고 그 변환을 $\operatorname{diag}(1,U_1)$로 확장한다. 삼각행렬의 대각은 고윳값 목록이므로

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

**증명.** $\dim\ker B\ge n-k$이므로 $\ker B$와 $\operatorname{span}(v_1,\ldots,v_{k+1})$의 차원 합이 $n$보다 크다. 교집합에서 단위벡터 $x$를 고르면 $Bx=0$이고 $x=\sum_{i\le k+1}c_iv_i$, $\sum_i|c_i|^2=1$이다. 따라서

$$\|(A-B)x\|^2=\|Ax\|^2=\sum_{i\le k+1}\sigma_i^2|c_i|^2\ge\sigma_{k+1}^2.$$

Frobenius 노름에서는 $P$를 $\operatorname{im}B$의 정사영으로 둔다. $(I-P)B=0$이고 각 열에 직교분해를 적용하면

$$
\|A-B\|_{\mathrm F}^2\ge \|(I-P)(A-B)\|_{\mathrm F}^2
=\sum_{i=1}^m a_i(1-w_i),
$$

여기서 $a_i=\sigma_i^2$ ($i\le r$), $a_i=0$ ($i>r$), $w_i=\|Pu_i\|^2$이다. 마지막 등식은 오른쪽에서 유니터리 $V$를 곱하여 $(I-P)AV$의 각 열의 노름을 합한 결과다. 정사영의 성질로 $0\le w_i\le1$이고,

$$\sum_iw_i=\sum_i u_i^*Pu_i=\operatorname{tr}(U^*PU)=\operatorname{tr}P=r(B)\le k.$$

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

차이행렬은 $\begin{pmatrix}0&0\\-1/2&1/2\\1/2&-1/2\end{pmatrix}=u_2v_2^T$이므로 두 노름의 오차는 모두 $1$이다. 특잇값이 경계에서 같으면 서로 다른 최적 근사가 나올 수 있다. 예를 들어 $I_2$의 계수 $1$ 근사에서 $\operatorname{diag}(1,0)$과 $\operatorname{diag}(0,1)$은 각각 두 노름에서 오차 $1$을 달성한다.

### 6.4.3. 특잇값의 섭동과 수치적 계수

**정리 6.9.** $A,E\in F^{m\times n}$이고 $1\le k\le\min(m,n)$이면

$$|\sigma_k(A+E)-\sigma_k(A)|\le\|E\|_2.$$

**증명.** 먼저 SVD에서 나오는 최소최대식을 확인한다.

$$\sigma_k(A)=\max_{\dim S=k}\ \min_{\substack{x\in S\\\|x\|=1}}\|Ax\|.$$

$S=\operatorname{span}(v_1,\ldots,v_k)$에서는 $\|Ax\|^2=\sum_{i=1}^k\sigma_i^2|v_i^*x|^2\ge\sigma_k^2$이고 $x=v_k$에서 등호다. 임의의 $k$차원 $S$는 $\operatorname{span}(v_k,\ldots,v_n)$과 비영 교집합을 가지므로 그 교집합의 단위벡터에서 $\|Ax\|^2\le\sigma_k^2$이다. $\sigma_k=0$인 경우도 이 계산에 포함된다. 영 특잇값과 직사각 크기 때문에 남는 $v_i$의 좌표는 $\|Ax\|^2$에 $0$을 기여한다. 따라서 위 최소최대식이 성립한다.

모든 단위벡터 $x$에 대해 $\|(A+E)x\|\le\|Ax\|+\|E\|_2$이다. 각 $S$에서 최솟값을 취하고 다시 $S$에 대해 최댓값을 취하면 $\sigma_k(A+E)\le\sigma_k(A)+\|E\|_2$이다. $A=(A+E)-E$로 같은 논리를 적용하면 역방향도 얻는다. $\square$

**허용오차와 계수.** $\tau\ge0$일 때 $\tau$보다 큰 특잇값의 개수를 $k_\tau$라고 하자. 6.8에 의해

$$k_\tau=\min\{r(B):\|A-B\|_2\le\tau\}.$$

실제로 처음 $k_\tau$개를 유지하면 남은 최대 특잇값은 $\tau$ 이하이다. 유지할 특잇값이 하나도 없으면 영행렬을 쓰며, 모든 양의 특잇값을 유지하면 오차는 $0$이다. $k_\tau>0$인 경우 그보다 작은 계수로 근사하면 최적 오차조차 $\sigma_{k_\tau}>\tau$이다. 예를 들어 $\operatorname{diag}(1,10^{-8})$의 정확한 계수는 $2$이고 허용오차 $\tau=10^{-6}$에서 위 최솟값은 $1$이다. 관측행렬의 교란이 $\|E\|_2\le\eta$이면 기준 $\tau$로부터 거리가 $\eta$보다 큰 특잇값은 정리 6.9에 의해 판정이 바뀌지 않는다.

## 6.5. 일반화역행렬과 Moore–Penrose 역행렬

$A\in F^{m\times n}$에 대해 $G\in F^{n\times m}$가 $AGA=A$이면 일반화역행렬이라 한다. 이 조건에서 $(AG)^2=(AGA)G=AG$이고 $(GA)^2=G(AGA)=GA$이다. $AG$는 $\operatorname{im}A$를 고정하고 모든 출력을 그 공간에 보내므로 그 공간으로의 사영이다. 또한 $Ax=0$이면 $GAx=0$이고, $GAx=0$이면 $Ax=AGAx=0$이므로 $\ker(GA)=\ker A$이다. $A$가 정사각 가역이면 $AGA=A$ 양쪽에 $A^{-1}$를 곱하여 $G=A^{-1}$를 얻는다. 일반적으로 이 사영들의 자기수반성은 별도 조건이다. 예를 들어 $A=\operatorname{diag}(1,0)$에서는 $g_{11}=1$인 모든 $G$가 일반화역이며 $G=\begin{pmatrix}1&1\\0&0\end{pmatrix}$이면 $AG=G$는 자기수반 조건을 위배한다.

**정리 6.10.** 다음 네 조건을 만족하는 $G$는 유일하며 이를 $A^+$라 한다.

$$AGA=A,\qquad GAG=G,\qquad (AG)^*=AG,\qquad (GA)^*=GA.$$

compact SVD $A=U_r\Sigma_r V_r^*$에서 $A^+=V_r\Sigma_r^{-1}U_r^*$이다. $r=0$이면 $A^+=0$이다.

**증명.** 제시한 $G$를 곱하면

$$AG=U_rU_r^*,\qquad GA=V_rV_r^*.$$

두 행렬은 자기수반이다. $U_rU_r^*A=A$이고 $V_rV_r^*G=G$이므로 나머지 두 조건도 성립한다. $A=0$이면 둘째 조건이 $G=0$을 요구한다.

유일성을 위해 네 조건을 만족하는 $G,H$를 잡는다. $AG,AH$는 자기수반 멱등이고 위에서 증명한 대로 상이 $\operatorname{im}A$이므로 유일한 정사영이다. 따라서 $AG=AH$이다. $GA,HA$ 역시 자기수반 멱등이고 핵이 $\ker A$이므로 상은 $(\ker A)^\perp$이다. 따라서 $GA=HA$이다. 두 등식을 각각 사용하면

$$G=G(AG)=G(AH)=(GA)H=(HA)H=H.$$

$\square$

**따름정리 (공식과 최소노름해).** SVD에서 $A^*A=V_r\Sigma_r^2 V_r^*$이고 $AA^*=U_r\Sigma_r^2 U_r^*$이므로

$$A^+=(A^*A)^+A^*=A^*(AA^*)^+.$$

예를 들어 첫 곱을 전개하면 $V_r\Sigma_r^{-2}V_r^*V_r\Sigma_r U_r^*=V_r\Sigma_r^{-1}U_r^*$이다. 최대 열계수이면 첫 식에서 $(A^*A)^+$가 통상역이고, 최대 행계수이면 둘째 식에서 $(AA^*)^+$가 통상역이다. 두 정사영 $AA^+$와 $A^+A$의 계수는 모두 $r(A)$이다.

$AA^+b=P_{\operatorname{im}A}b$이므로 $A^+b$는 최소제곱해다. 모든 최소제곱해는 같은 적합값을 갖고, 따라서 해집합은

$$
A^+b+\ker A
=\{A^+b+(I-A^+A)z:z\in F^n\}
$$

이다. 마지막 식에서 $I-A^+A$는 $\ker A$로의 정사영이다. $A^+b$는 $V_r$의 열들의 선형결합이므로 $\ker A$에 직교한다. 따라서 $h\in\ker A$에 대해 $\|A^+b+h\|^2=\|A^+b\|^2+\|h\|^2$이며, 유일한 최소노름해는 $A^+b$다.

**일반화역으로 정사영 구하기.** $K=A^*A$와 $KGK=K$에 대해 $AGA^*=AA^+$이다. 이유를 확인하려면 먼저 $\operatorname{im}K\subseteq\operatorname{im}A^*$이고 두 공간의 차원은 정리 6.2에 의해 모두 $r(A)$임을 이용한다. 따라서 임의의 $b$에 대해 $A^*b=Kt$인 $t$가 존재한다. 이제

$$K(GA^*b)=KGKt=Kt=A^*b.$$

즉 $GA^*b$가 정규방정식의 해다. 04 정리 4.11에 의해 그 적합값 $AGA^*b$는 $P_{\operatorname{im}A}b$이다. 특히 $G=K^+$가 가능하다. $G$는 $A^*A$의 일반화역이므로 크기는 $n\times n$이다.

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

02의 정확한 계수분해가 이미 주어져 있다면, 위 공식으로 $r\times r$인 두 Gram 선형계를 사용해 같은 해를 구할 수 있다. 예를 들어 6.7의 행렬에서 $C=(1,2)^T$, $R=(1,1)$로 두면 $C^*C=5$, $RR^*=2$이므로 $A^+=R^*C^*/10$이다. 일반 곱에는 이 역순 공식이 자동으로 성립하지 않는다. 예를 들어 $C=\operatorname{diag}(1,2)$, $R=(1,1)^T$이면 $(CR)^+=(1,2)/5$이지만 $R^+C^+=(1/2,1/4)$이다. 위 정리에서는 두 최대계수 조건으로 중간의 $I_r$ 두 개를 얻었다.

**작은 특잇값과 최소제곱해의 민감도.** compact SVD에 의해

$$A^+b=\sum_{i=1}^r\frac{u_i^*b}{\sigma_i}v_i.$$

따라서 $b$에 $\delta b=\varepsilon u_i$가 더해지면 최소노름해는 정확히 $(\varepsilon/\sigma_i)v_i$만큼 변한다. 특히 $r>0$이면 $\|A^+\|_2=1/\sigma_r$이다. 허용오차 $\tau$를 주고 $A_{k_\tau}$의 의사역행렬을 사용하면 유지한 방향에서만 역수를 취한다. 예를 들어 $A=\operatorname{diag}(1,10^{-8})$, $\delta b=(0,10^{-8})^T$이면 통상역에 의한 해의 변화는 $(0,1)^T$이다. $\tau=10^{-6}$에서 절단한 행렬은 $\operatorname{diag}(1,0)$이고 그 의사역행렬을 사용하면 이 교란에 대한 해의 변화는 $0$이다. 절단은 원래 문제에서 작은 특잇값이 담당하던 방향의 적합도 함께 제거한다.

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

**증명.** 각 부분공간 내부의 극값은 단위구면 위의 연속함수의 극값이므로 존재한다. $S_0=\operatorname{span}(q_1,\ldots,q_k)$에서는 모든 Rayleigh 몫이 $\lambda_k$ 이상이고 $q_k$에서 $\lambda_k$이다. 임의의 $k$차원 $S$는 $T_0=\operatorname{span}(q_k,\ldots,q_n)$과 비영벡터를 공유한다. 차원 합이 $n+1$이기 때문이다. 그 벡터의 몫은 $\lambda_k$ 이하이므로 $S$에서의 최솟값도 $\lambda_k$ 이하이다. 따라서 첫 등식이 성립한다. 마찬가지로 $T_0$에서는 최댓값이 $\lambda_k$이고, 임의의 $(n-k+1)$차원 $T$는 $S_0$와 비영벡터를 공유한다. 그 벡터의 몫은 $\lambda_k$ 이상이므로 $T$에서의 최댓값도 $\lambda_k$ 이상이다. 두 번째 등식이 성립한다. $\square$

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

같은 크기의 행렬에 대해 $\operatorname{tr}(A^*B)=\sum_{ij}\bar a_{ij}b_{ij}$는 성분을 모은 벡터의 표준내적이므로

$$|\operatorname{tr}(A^*B)|^2\le\|A\|_{\mathrm F}^2\|B\|_{\mathrm F}^2.$$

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
AA^+=\operatorname{diag}(1,0,0),\qquad
A^+A=\frac15\begin{pmatrix}1&2\\2&4\end{pmatrix}.
$$

두 정사영의 상은 각각 $\operatorname{span}((1,0,0)^T)$와 $\operatorname{span}((1,2)^T)$이므로 두 계수는 $1$이다.

**문제 3. 합동과 관성.** $A=\operatorname{diag}(2,-3,0)$에 대해 가역 대각행렬 $C$를 골라 $C^TAC=\operatorname{diag}(1,-1,0)$으로 만들고 관성을 확인하라.

**풀이.** $C=\operatorname{diag}(1/\sqrt2,1/\sqrt3,1)$로 두면 대각곱은 $(2/2,-3/3,0)=(1,-1,0)$이다. 두 행렬의 양·음·영 고윳값 개수는 모두 $(1,1,1)$이다.

## 원문에 있던 주요 주제의 위치

| 원문의 주제 | 개정 위치 |
|---|---|
| Gram 행렬의 계수와 정부호성, 주행렬식 판정 | §6.1 |
| 제곱근과 Newton 반복, LU·LDU·Cholesky·QR | §6.2 |
| 특잇값 분해의 차원·네 기본 부분공간·행렬식 | §6.3 |
| 행렬 노름, Schur 삼각화, 절단 SVD | §6.4 |
| 일반화역행렬과 Moore–Penrose 역행렬, 최소노름해 | §6.5 |
| Rayleigh 몫, Loewner 순서, Hadamard·Minkowski 부등식과 등호 조건 | §6.6 |

## 참고문헌

- Sheldon Axler, *Linear Algebra Done Right*, 4판, 7장 및 9장 (양의 연산자, 특잇값 분해, 이차형식). [공개 교재](https://link.springer.com/book/10.1007/978-3-031-41026-0)
- Nicholas Hu, *The singular value decomposition* (특잇값 분해, 저계수 근사). [UCLA 강의 노트](https://www.math.ucla.edu/~njhu/notes/nla/eig/svd/)

- Christophe Giraud, *Mathematics for Artificial Intelligence*, 특잇값의 섭동 부등식. [강의 노트](https://www.imo.universite-paris-saclay.fr/~christophe.giraud/Orsay/MIA.pdf)
