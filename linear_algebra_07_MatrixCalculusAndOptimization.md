# 07. 행렬미적분과 최적화

이 장에서는 행렬의 작은 변화가 함수값에 미치는 1차 효과를 선형사상으로 구한다. 그 사상을 좌표로 적으면 야코비안이 되고, 출력이 스칼라이면 내적을 이용해 그래디언트로 나타낼 수 있다. 이 표기를 이용해 역행렬·행렬식의 미분을 구하고, 최소제곱과 제약 이차최적화를 다룬다.

이 장의 변수와 행렬은 실수이고 벡터는 열벡터다. 벡터에는 유클리드 내적을, 행렬에는 $\langle A,B\rangle_{\mathrm F}=\operatorname{tr}(A^TB)$를 사용한다. $I_n$은 $n$차 항등행렬이다. 복소수 행렬도 실수부와 허수부를 독립적인 실수 좌표로 펼쳐 미분할 수 있으나, 아래 그래디언트 공식을 적용할 때에는 그 좌표 규약을 별도로 정해야 한다.

## 7.1. 열 우선 벡터화와 Kronecker 곱

### 7.1.1. 벡터화 항등식

$X\in\mathbb R^{m\times n}$의 열을 순서대로 쌓은 벡터가 $\operatorname{vec}X$다. $x_{ij}$의 위치는 $i+(j-1)m$이다. 예를 들어

$$
X=\begin{pmatrix}a&b&c\\d&e&f\end{pmatrix},\quad
\operatorname{vec}X=(a,d,b,e,c,f)^T,\quad
\operatorname{vec}(X^T)=(a,b,c,d,e,f)^T.
$$

**정리 7.1.** $A\in\mathbb R^{m\times p}$, $X\in\mathbb R^{p\times q}$, $B\in\mathbb R^{q\times n}$이면

$$\operatorname{vec}(AXB)=(B^T\otimes A)\operatorname{vec}X.$$

**증명.** $X=[x_1\ \cdots\ x_q]$라 하자. $AXB$의 $k$번째 열은 $\sum_{j=1}^q b_{jk}Ax_j$이다. 오른쪽에서 $B^T\otimes A$의 $(k,j)$ 블록이 $b_{jk}A$이므로 $k$번째 출력 블록도 이 열과 같다. 양쪽은 모두 $mn$차원이며 각 블록이 일치한다. $\square$

$B=I_q$ 또는 $A=I_p$를 대입하면 각각 왼쪽 곱과 오른쪽 곱의 벡터화 공식을 얻는다. 또한 같은 크기의 $A,B$에 대해 $\operatorname{tr}(A^TB)=\sum_{ij}a_{ij}b_{ij}=(\operatorname{vec}A)^T\operatorname{vec}B$이다. 예를 들어 $Z$가 $m\times n$, $B$가 $m\times m$, $A,C$가 $n\times n$이면

$$
\operatorname{tr}(AZ^TBZC)
=\operatorname{tr}(Z^TBZCA)
=(\operatorname{vec}Z)^T((CA)^T\otimes B)\operatorname{vec}Z.
$$

첫 등식은 대각합의 순환성, 두 번째는 Frobenius 내적과 정리 7.1에서 따른다. 스칼라 전체를 전치하면 가운데 행렬을 $CA\otimes B^T$로 써도 값이 같다.

### 7.1.2. 교환·복제·제거행렬

교환행렬 $K_{m,n}$은 $\operatorname{vec}(X^T)=K_{m,n}\operatorname{vec}X$를 만족하는 순열행렬이다. $i+(j-1)m$번째 표준기저벡터를 $j+(i-1)n$번째 표준기저벡터로 보낸다. 전치를 두 번 하면 원래 행렬이 되므로 $K_{m,n}^{-1}=K_{n,m}$이고, 순열행렬이므로 $K_{m,n}^{-1}=K_{m,n}^T$이다. $m=n$에서는 대칭이며 제곱이 항등이다. 위의 $2\times3$ 예에서 $K_{2,3}$은 성분을 $(1,3,5,2,4,6)$의 순서로 읽으며, 되돌리는 연산은 $K_{3,2}$이다.

$A:m\times p$, $B:n\times q$에 대해

$$K_{n,m}(A\otimes B)=(B\otimes A)K_{q,p},\qquad B\otimes A=K_{n,m}(A\otimes B)K_{p,q}.$$

실제로 $x\in\mathbb R^p,y\in\mathbb R^q$에 대해 $x\otimes y=\operatorname{vec}(yx^T)$이므로 $K_{q,p}(x\otimes y)=y\otimes x$이다. 첫 등식의 두 행렬을 $x\otimes y$에 적용하면 모두 $By\otimes Ax$이다. $x,y$를 각각 표준기저에서 고르면 이러한 벡터들이 전체 기저를 이루므로 두 행렬은 같다. 두 번째 등식은 오른쪽에서 역순열을 곱해 얻는다.

대칭행렬 $S$의 하삼각 원소를 열 우선으로 쌓은 벡터가 $\operatorname{vech}S$다. 예를 들어

$$
S=\begin{pmatrix}a&b&c\\b&d&e\\c&e&f\end{pmatrix},
\quad \operatorname{vech}S=(a,b,c,d,e,f)^T,\quad
\operatorname{vec}S=(a,b,c,b,d,e,c,e,f)^T.
$$

$d=n(n+1)/2$라 하면 복제행렬 $D_n\in\mathbb R^{n^2\times d}$는 $\operatorname{vec}S=D_n\operatorname{vech}S$로 정의된다. 비대각 원소의 좌표 하나를 대칭 위치 두 곳에 넣고 대각 원소는 한 곳에 넣는다. 제거행렬 $L_n$은 하삼각 위치만 읽으므로 $L_nD_n=I_d$이다. 따라서 $D_n$의 열은 독립이다. 예를 들어

$$D_2=\begin{pmatrix}1&0&0\\0&1&0\\0&1&0\\0&0&1\end{pmatrix}.$$

## 7.2. 미분, 야코비안과 그래디언트

**정의 7.1 (미분).** 열린 정의역에서 함수 $f$가 $x$에서 미분 가능하다는 것은 선형사상 $Df(x)$가 존재하여

$$f(x+h)=f(x)+Df(x)[h]+r(h),\qquad \frac{\|r(h)\|}{\|h\|}\longrightarrow0$$

을 만족한다는 뜻이다. $h$는 입력의 변화량이고 $Df(x)[h]$는 그 변화에 대한 1차 출력이다. 미분이 존재하면 좌표방향 $h=te_j$에서 위 식을 $t$로 나누어 극한을 취할 수 있으므로 $Df(x)[e_j]$는 $j$번째 편미분 열이다. 따라서 $g:\mathbb R^n\to\mathbb R^m$의 미분을 표준기저로 표현한 행렬은

$$J_g(x)=(\partial g_i/\partial x_j)_{i,j}\in\mathbb R^{m\times n},\qquad dg=J_g(x)\,dx$$

이다. 행은 출력 성분, 열은 입력 성분이다. 행렬함수 $Y(X)$의 경우 $Y:m\times n$, $X:p\times q$이면

$$d\operatorname{vec}Y=J_Y(X)d\operatorname{vec}X,\qquad J_Y(X)\in\mathbb R^{mn\times pq}.$$

**연쇄법칙.** $h$가 $x$에서, $g$가 $h(x)$에서 미분 가능하면

$$J_{g\circ h}(x)=J_g(h(x))J_h(x).$$

실제로 입력 변화 $u$에 대해 $\Delta h=J_hu+o(\|u\|)$이므로 $\|\Delta h\|=O(\|u\|)$이다. 이를 $g$의 전개에 대입하면 $J_g\Delta h=J_gJ_hu+o(\|u\|)$이고 $g$의 나머지도 $o(\|u\|)$이다. 따라서 두 선형사상을 그 순서대로 합성한다.

**정의 7.2 (그래디언트).** 스칼라 함수의 미분은 $Df(x)[h]=(\nabla f(x))^Th$로 쓴다. $\nabla f$는 열벡터이고 스칼라 출력의 야코비안은 $(\nabla f)^T$이다. 행렬 입력에 대해서는

$$Df(X)[H]=\operatorname{tr}(G^TH),\qquad G=\nabla_X f$$

로 정의한다. $H=E_{ij}$를 대입하면 $G_{ij}=\partial f/\partial x_{ij}$이므로 $G$의 크기는 $X$와 같다. 미분식 $df=\operatorname{tr}(G^TdX)$는 이 관계에서 변화량을 $dX$로 표기한 것이다.

**예제 7.1 (극좌표).** $g(r,\theta)=(r\cos\theta,r\sin\theta)^T$에서

$$J_g=\begin{pmatrix}\cos\theta&-r\sin\theta\\\sin\theta&r\cos\theta\end{pmatrix},\qquad \det J_g=r.$$

$r>0$이고 좌표변환이 일대일인 각도 범위에서 면적요소는 $dx\,dy=|\det J_g|\,dr\,d\theta=r\,dr\,d\theta$이다. $J_g$는 변화량을 보내는 행렬이고 $\det J_g$는 그 행렬에서 계산하는 스칼라다.

스칼라 $t$에 의존하는 행렬은 성분별로 미분한다. 예를 들어

$$A(t)=\begin{pmatrix}t^2&2t\\3t&t^3\end{pmatrix}
\quad\Longrightarrow\quad A'(t)=\begin{pmatrix}2t&2\\3&3t^2\end{pmatrix}.$$

합과 상수배는 성분별로 미분하고, $(AB)_{ij}=\sum_k a_{ik}b_{kj}$에 곱의 법칙을 적용하면 $(AB)'=A'B+AB'$이다. 같은 원리로 $d(AB)=(dA)B+A(dB)$이다. 두 변수의 변화량을 동시에 전개할 때 생기는 $(\Delta A)(\Delta B)$는 2차항이므로 미분에 남지 않는다. 특히 $(A^2)'=A'A+AA'$이고 $AA'=A'A$일 때 $2AA'$로 쓸 수 있다.

## 7.3. 스칼라 함수의 행렬·벡터 미분

### 7.3.1. 기본 공식

아래에서 $A,B,a,b$는 상수이고 곱의 크기는 호환된다고 가정한다.

| 함수 | 그래디언트 |
|---|---|
| $a^Tx$ | $a$ |
| $x^Tx$ | $2x$ |
| $b^TAx$ | $A^Tb$ |
| $x^TAx$ | $(A+A^T)x$ |
| $\|Ax-b\|^2$ | $2A^T(Ax-b)$ |
| $\operatorname{tr}(X)$ | $I$ |
| $\operatorname{tr}(AX)$ | $A^T$ |
| $\operatorname{tr}(X^TAX)$ | $(A+A^T)X$ |
| $\operatorname{tr}(XBX^T)$ | $X(B+B^T)$ |
| $\operatorname{tr}(X^2)$ | $2X^T$ |
| $\|X\|_{\mathrm F}^2$ | $2X$ |

$a^Tx$와 $b^TAx$는 선형이므로 변화량에 $dx$를 대입하면 미분이 된다. 벡터함수 $u,v:\mathbb R^n\to\mathbb R^m$에 대해서는

$$
d(u^Tv)=(du)^Tv+u^Tdv =(J_u^Tv+J_v^Tu)^Tdx.
$$

$u=x,v=Ax$를 대입하면 이차형식 공식이 나오며, $u=v=x$를 대입하면 $\nabla(x^Tx)=2x$이다. $u=v=Ax-b$를 대입하면 잔차제곱의 그래디언트를 얻는다. 벡터함수 $Ax$와 $A^Tx$의 야코비안은 각각 $A,A^T$이다. 행벡터 $x^TA$의 출력 좌표를 열로 쌓으면 $A^Tx$에 해당한다.

대각합에서는 $\operatorname{tr}(dX)=\operatorname{tr}(I^TdX)$와 $\operatorname{tr}(A\,dX)=\operatorname{tr}((A^T)^TdX)$를 읽는다. 곱을 포함하면

$$
\begin{aligned}
d\operatorname{tr}(X^TAX)
&=\operatorname{tr}((dX)^TAX)+\operatorname{tr}(X^T A\,dX)\\
&=\operatorname{tr}((AX)^T dX)+\operatorname{tr}((A^TX)^T dX),\\
d\operatorname{tr}(XBX^T)
&=\operatorname{tr}((dX)BX^T)+\operatorname{tr}(XB(dX)^T)\\
&=\operatorname{tr}((XB^T)^T dX)+\operatorname{tr}((XB)^T dX).
\end{aligned}
$$

여기서는 대각합의 전치 불변성과 순환성을 사용했다. $\operatorname{tr}(X^2)$의 미분은 $\operatorname{tr}((dX)X+X dX)=2\operatorname{tr}(X dX)$이므로 $2X^T$가 나온다. $\|X\|_{\mathrm F}^2=\operatorname{tr}(X^TX)$는 $A=I$인 경우다.

### 7.3.2. 대칭 제약과 독립 좌표

$X=X^T$로 제한하면 허용되는 변화량 $H$도 대칭이다. 비제약 그래디언트가 $G$일 때

$$\operatorname{tr}(G^TH)=\left\langle\frac{G+G^T}{2},H\right\rangle_{\mathrm F}$$

이다. 실제로 반대칭부분은 대칭 $H$와 Frobenius 내적이 $0$이다. 따라서 대칭행렬 공간의 그래디언트는 $(G+G^T)/2$이다. 한편 $s=\operatorname{vech}X$를 유클리드 좌표로 사용하면

$$df=(\operatorname{vec}G)^TD_n\,ds,\qquad \nabla_s f=D_n^T\operatorname{vec}G.$$

이는 $D_n$이 비대각 변화량을 두 위치에 복제하기 때문이다.

**예제 7.2.** $X=\begin{pmatrix}x&z\\z&y\end{pmatrix}$, $f(X)=\operatorname{tr}(XB)$라 하면

$$f=xb_{11}+z(b_{12}+b_{21})+yb_{22},\qquad
\nabla_{(x,z,y)}f=(b_{11},b_{12}+b_{21},b_{22})^T.$$
대칭공간에서 Frobenius 그래디언트의 비대각 원소는 $(b_{12}+b_{21})/2$다. Frobenius 내적을 취할 때 이 원소가 두 위치에서 각각 $dz$와 곱해져, 독립 좌표에서의 계수 $b_{12}+b_{21}$과 일치한다.

## 7.4. 행렬 출력의 야코비안, 역행렬과 행렬식

### 7.4.1. 행렬함수의 야코비안

$f(X+H)$를 전개하여 $H$에 선형인 항을 뽑고, 그 항에 정리 7.1을 적용한다.

| $Y$와 입력 크기 | $DY(X)[H]$ | 열 우선 야코비안과 크기 |
|---|---|---|
| $AX$, $A:m\times p$, $X:p\times q$ | $AH$ | $I_q\otimes A$, $mq\times pq$ |
| $XB$, $X:p\times q$, $B:q\times n$ | $HB$ | $B^T\otimes I_p$, $pn\times pq$ |
| $X^2$, $X:n\times n$ | $HX+XH$ | $X^T\otimes I_n+I_n\otimes X$, $n^2\times n^2$ |
| $X^TX$, $X:m\times n$ | $H^TX+X^TH$ | $(X^T\otimes I_n)K_{m,n}+I_n\otimes X^T$, $n^2\times mn$ |

예를 들어 $(X+H)^T(X+H)=X^TX+H^TX+X^TH+H^TH$이다. $\|H^TH\|_{\mathrm F}\le\|H\|_{\mathrm F}^2$이므로 마지막 항은 미분의 나머지다. 첫 번째 선형항을 벡터화하면 $(X^T\otimes I_n)\operatorname{vec}(H^T)=(X^T\otimes I_n)K_{m,n}\operatorname{vec}H$이고, 둘째 항을 벡터화하면 $(I_n\otimes X^T)\operatorname{vec}H$이다. 두 Kronecker 인수는 $n^2\times mn$, 교환행렬은 $mn\times mn$이다. $X^2$의 경우에도 $(X+H)^2=X^2+HX+XH+H^2$에서 같은 절차를 적용한다.

### 7.4.2. 역행렬의 미분

**정리 7.2.** 가역 $X\in\mathbb R^{n\times n}$에서

$$D(X^{-1})[H]=-X^{-1}HX^{-1},\qquad J_{X^{-1}}=-(X^{-T}\otimes X^{-1}).$$

**증명.** 행렬식이 연속이므로 충분히 작은 $H$에 대해 $X+H$는 가역이다. 여인수 공식으로 역행렬 함수는 이 열린 집합에서 미분 가능하다. $XX^{-1}=I$를 미분하면

$$HX^{-1}+X D(X^{-1})[H]=0.$$

왼쪽에서 $X^{-1}$을 곱해 미분을 얻고, 벡터화하여 야코비안을 얻는다. $\square$

$t$에 의존하는 $A(t)$에 대해서는 $H=A'(t)$를 대입하면 $(A^{-1})'=-A^{-1}A'A^{-1}$이다. 상수벡터 $a,b$에 대해

$$
d(b^TX^{-1}a)=-b^TX^{-1}(dX)X^{-1}a =\operatorname{tr}(-X^{-1}ab^TX^{-1}dX).
$$

따라서 $\nabla_X(b^TX^{-1}a)=-X^{-T}ba^TX^{-T}$이다.

**응용 7.1 (선형계의 민감도).** $A(t)x(t)=b(t)$이고 $A(t)$가 가역이면 $A'x+Ax'=b'$이다. 따라서 $Ax'=b'-A'x$를 풀어 도함수를 구한다. 예를 들어 $b$가 고정되어 있고 $A(t)=A_0+tH$이면 $x'(0)=-A_0^{-1}Hx(0)$이다. 06의 선형계 분해를 이용하면 역행렬을 따로 구성할 필요 없이 같은 분해로 이 식을 계산할 수 있다.

### 7.4.3. Jacobi 공식과 log-det

**정리 7.3.** 모든 정사각행렬 $X$에서

$$D(\det)(X)[H]=\operatorname{tr}(\operatorname{adj}(X)H),\qquad
\nabla_X\det(X)=\operatorname{adj}(X)^T.$$

**증명.** 행렬식은 모든 원소에 대한 다항식이므로 특이행렬에서도 미분 가능하다. $i$번째 행으로 라플라스 전개하면 $x_{ij}$의 편미분은 여인수 $C_{ij}$다. 따라서 $D(\det)(X)[H]=\sum_{ij}C_{ij}h_{ij}$이다. $\operatorname{adj}(X)_{ji}=C_{ij}$이므로 이 합은 $\operatorname{tr}(\operatorname{adj}(X)H)$와 같다. $\square$

가역이면 $\operatorname{adj}(X)=\det(X)X^{-1}$이므로

$$d\det X=\det X\,\operatorname{tr}(X^{-1}dX),\quad
\nabla_X\det X=\det X\,X^{-T},\quad
\frac{d}{dt}\det A(t)=\det A(t)\operatorname{tr}(A(t)^{-1}A'(t)).$$

마지막 식은 $A(t)$가 해당 시점에 가역인 경우다. 예를 들어 $A(t)=\operatorname{diag}(1,t)$에서 $t=0$의 역행렬은 존재하지 않지만 $\det A(t)=t$이므로 도함수는 $1$이다. 여인수 공식으로도 같은 값을 얻는다.

$\log\det X$의 실수 정의역은 $\det X>0$인 실수 행렬이다. $\log|\det X|$는 모든 가역 실수 행렬에서 정의된다. 가역행렬 근방에서는 행렬식의 부호가 일정하므로 두 함수가 각각 정의된 곳에서 미분은 $\operatorname{tr}(X^{-1}dX)$이다. 대칭 양의 정부호 원뿔에서는 대칭 방향 $H$에 대해 역행렬 미분으로

$$
D^2(\log\det)(X)[H,H]
=-\operatorname{tr}(X^{-1}HX^{-1}H)
=-\|X^{-1/2}HX^{-1/2}\|_{\mathrm F}^2
$$

이다. 마지막 등식은 대각합의 순환성과 $X^{-1/2}HX^{-1/2}$의 대칭성에서 따른다. $H\ne0$이면 가운데 행렬도 비영이다. 두 양의 정부호행렬을 잇는 선분의 이차형식은 각각의 양의 이차형식의 가중합이므로 선분 전체가 양의 정부호다. 따라서 위 이계 도함수는 서로 다른 두 행렬을 잇는 선분 내부에서 음수이고, $\log\det$는 이 원뿔에서 엄격히 오목하다.

## 7.5. Hessian, 볼록성 및 Newton 방법

### 7.5.1. 국소 극값과 이계 미분

$f$가 열린 집합에서 $C^2$이면 Hessian $H_f(x)$는 $\nabla f$의 야코비안이다. 혼합편미분이 교환되므로 대칭이고 Taylor 전개는

$$f(x+h)=f(x)+\nabla f(x)^Th+\tfrac12h^TH_f(x)h+o(\|h\|^2)$$

이다. 이 전개는 $\phi(t)=f(x+th)$에 대한 이계 Taylor 공식에서 얻는다. 나머지항은 적분형으로 $\int_0^1(1-t)h^T[H_f(x+th)-H_f(x)]h\,dt$이며, Hessian의 연속성에 의해 $\|h\|^2$로 나눈 값이 $0$으로 간다.

**정리 7.4.** 내부 국소극소점 $x_*$에서는 $\nabla f(x_*)=0$ 및 $H_f(x_*)\succeq0$이 필요하다. 국소극대점에서는 $\nabla f(x_*)=0$ 및 $H_f(x_*)\preceq0$이 필요하다. 정지점에서 Hessian이 양의 정부호이면 엄격한 국소극소, 음의 정부호이면 엄격한 국소극대다. 부정치이면 임의로 가까운 곳에 더 큰 값과 더 작은 값이 모두 존재한다.

**증명.** 국소극소점에서 모든 방향 $v$에 대해 $t\mapsto f(x_*+tv)$는 $0$에서 국소극소이므로 $\nabla f(x_*)^Tv=0$이고 $v^TH_f(x_*)v\ge0$이다. 첫 등식이 모든 $v$에 대해 성립하므로 그래디언트가 $0$이고, 둘째 부등식은 준정부호의 정의다. 극대에는 $-f$를 적용한다.

정지점에서 $H_f(x_*)\succ0$이면 $c=\lambda_{\min}(H_f(x_*))>0$에 대해 이차항은 $c\|h\|^2/2$ 이상이다. 충분히 작은 $h$에서 나머지항의 절댓값은 $c\|h\|^2/4$ 이하이므로 $h\ne0$에서 $f(x_*+h)>f(x_*)$이다. 음의 정부호는 $-f$로 얻는다. 부정치이면 $v_+^TH_fv_+>0$, $v_-^TH_fv_-<0$인 방향을 택한다. $h=tv_+$와 $h=tv_-$를 각각 대입하면 충분히 작은 $t\ne0$에서 함수값의 차이가 서로 반대 부호다. $\square$

특이한 Hessian만으로는 결과를 결정하기 어렵다. $x^4,-x^4,x^3$은 원점에서 도함수와 이계 도함수가 모두 $0$이며 각각 엄격한 극소, 엄격한 극대, 극값이 없는 정지점을 준다. 또한 $\det H>0$만으로는 양의 정부호를 판단할 수 없다. $-I_2$와 $\operatorname{diag}(1,-1,-1)$의 행렬식은 둘 다 $1$이다. 반면 $H=\begin{pmatrix}2&1\\1&3\end{pmatrix}$는 선도 주행렬식 $2,5$가 양수여서 06의 Sylvester 판정에 의해 양의 정부호다.

### 7.5.2. 볼록성과 전역 최적성

**정의 7.3.** 볼록집합 $D$의 임의의 $x,y$와 $0\le t\le1$에 대해

$$f((1-t)x+ty)\le(1-t)f(x)+tf(y)$$

이면 $f$를 볼록함수라 한다. $x\ne y$, $0<t<1$에서 항상 엄격하면 엄격볼록이다.

**정리 7.5.** 열린 볼록집합 $D$에서 미분 가능한 함수가 볼록일 필요충분조건은 모든 $x,y\in D$에 대해

$$f(y)\ge f(x)+\nabla f(x)^T(y-x)$$

인 것이다. $f\in C^2$이면 이는 $D$ 전체에서 $H_f(x)\succeq0$인 것과 동치다.

**증명.** 볼록성에서 $[f(x+t(y-x))-f(x)]/t\le f(y)-f(x)$이고 $t\downarrow0$을 취하면 접평면 부등식을 얻는다. 역으로 $z=(1-t)x+ty$에서 접평면 부등식을 $x$와 $y$에 적용해 각각 $1-t,t$를 곱한 뒤 합한다. $(1-t)(x-z)+t(y-z)=0$이므로 그래디언트 항이 소거되어 볼록성이 나온다.

이제 $H_f\succeq0$이면 $\phi(t)=f(x+t(y-x))$의 이계 도함수가 음이 아니므로 $\phi'(t)\ge\phi'(0)$이다. 적분하면 $\phi(1)-\phi(0)\ge\phi'(0)$이므로 접평면 부등식이 성립한다. 역으로 볼록이면 $x\pm tv$가 정의역에 들어가는 작은 $t$에 대해 $f(x+tv)+f(x-tv)-2f(x)\ge0$이다. $t^2$로 나누고 Taylor 전개의 극한을 취하면 $v^TH_f(x)v\ge0$이다. $\square$

볼록함수에서 정지점은 접평면 부등식에 의해 전역 최소점이다. 엄격볼록이면 서로 다른 두 최소점의 중점에서 더 작은 값이 생기므로 최소점은 최대 하나다. $D$ 전체에서 Hessian이 양의 정부호이면 모든 비상수 선분 방향에서 이계 도함수가 양수이므로 엄격볼록이다. 예를 들어 $x^4$는 원점의 Hessian이 $0$이어도 도함수 $4x^3$가 엄격히 증가하므로 엄격볼록이다.

**최소제곱에 적용.** $A\in\mathbb R^{n\times p}$, $y\in\mathbb R^n$에 대해

$$
L(\beta)=\|y-A\beta\|^2
=y^Ty-2\beta^TA^Ty+\beta^TA^TA\beta.
$$

교차항 두 개는 서로 전치인 스칼라이므로 같다. $A^TA$가 대칭이어서

$$\nabla L(\beta)=2A^T(A\beta-y),\qquad H_L=2A^TA\succeq0.$$

따라서 정규방정식의 해가 전역 최소점이다. 해의 존재와 적합값의 유일성은 04 정리 4.11을 참조한다. 최대 열계수이면 Hessian이 양의 정부호여서 계수도 유일하다. $h\in\ker A$이면 $A(\beta+h)=A\beta$이므로 목적함수는 그 방향에서 일정하다.

출력이 여러 열일 때도 $A\in\mathbb R^{n\times p}$, $Y\in\mathbb R^{n\times k}$, $B\in\mathbb R^{p\times k}$이면

$$\|AB-Y\|_{\mathrm F}^2=\sum_{j=1}^k\|Ab_j-y_j\|^2,\qquad
\nabla_B\|AB-Y\|_{\mathrm F}^2=2A^T(AB-Y).$$

각 열의 최소제곱문제를 따로 풀 수 있으므로 $A^TAB=A^TY$는 항상 가해다. 06 §6.5에 의해 $A^+Y$는 각 열의 최소노름해를 모은 행렬이고, 따라서 Frobenius 노름이 가장 작은 유일한 해다.

### 7.5.3. 방정식과 최적화의 Newton 단계

$g:\mathbb R^n\to\mathbb R^n$에서 방정식 $g(x)=0$을 푼다고 하자. $x_k$에서 현재의 $g(x_k)$를 없애기 위해 선형 근사 $g(x_k)+J_g(x_k)h_k=0$을 사용한다. 따라서

$$J_g(x_k)h_k=-g(x_k),\qquad x_{k+1}=x_k+h_k.$$

야코비안이 가역이면 이 선형계의 해가 유일하다. 구현에서는 이 선형계를 직접 푼다.

- **스칼라 예제.** $g(x)=x^2-2$, $x_0=1$이면 $x_{k+1}=(x_k+2/x_k)/2$이다. $x_1=3/2$, $x_2=17/12$이고, 이후 수렴은 06 §6.2.1의 양수 제곱근 반복에서 보였다.
- **벡터 예제.** $g(x,y)=(x^2+y-2,x+y^2-2)^T$이면 $J_g=\begin{pmatrix}2x&1\\1&2y\end{pmatrix}$이다. $(1,1)$은 해다. $(2,2)$에서는 $g=(4,4)^T$이고 두 행의 합이 각각 $5$이므로 $h=(-4/5,-4/5)^T$가 선형계의 해다. 다음 점은 $(6/5,6/5)$이다. $4xy-1=0$인 점에서는 이 야코비안이 특이하다.

최적화에서는 $g=\nabla f$로 두므로 $H_f(x_k)h_k=-\nabla f(x_k)$이다. $H_f\succ0$이고 $\nabla f\ne0$이면

$$\nabla f^Th_k=-\nabla f^T H_f^{-1}\nabla f<0.$$

따라서 $t\downarrow0$에서 $f(x_k+th_k)=f(x_k)+t\nabla f^Th_k+o(t)$이므로 충분히 작은 양의 보폭은 함수값을 줄인다. $t=1$에서 감소하거나 임의의 초기점에서 수렴한다는 결론은 여기서 나오지 않는다. 감쇠 Newton에서는 $x_{k+1}=x_k+t_kh_k$로 쓰고, 예를 들어 $t=1,1/2,1/4,\ldots$ 중 $f(x_k+th_k)\le f(x_k)+ct\nabla f^Th_k$ ($0<c<1$)를 만족하는 첫 값을 택할 수 있다. 하강 방향에서는 위 1차 전개로 충분히 작은 $t$에서 이 검사가 통과한다.

**심화 (국소 이차수렴).** $g(x_*)=0$이고 $J_g(x_*)$가 가역이며, 그 근방에서 $J_g$가 Lipschitz 연속이라고 하자. $e_k=x_k-x_*$로 두면 선분 적분과 Newton 식에서

$$
e_{k+1}
=J_g(x_k)^{-1}\int_0^1\big[J_g(x_k)-J_g(x_*+te_k)\big]e_k\,dt.
$$

가역성과 연속성에 의해 작은 닫힌 공에서 역의 노름을 $M$으로 제한할 수 있다. Lipschitz 상수를 $L$로 두면 대괄호의 노름은 $L(1-t)\|e_k\|$ 이하이므로 $\|e_{k+1}\|\le (ML/2)\|e_k\|^2$이다. 초기 오차를 공의 반경보다 작게 하고 $(ML/2)\|e_0\|\le1/2$로 잡으면 모든 반복이 공 안에 남으며 이차수렴 상계가 유지된다.

## 7.6. 다항식 보간과 최소제곱 적합

### 7.6.1. 보간의 존재와 유일성

**정리 7.6.** 서로 다른 실수 $t_1,\ldots,t_n$과 임의의 $y_1,\ldots,y_n$에 대해 $p(t_i)=y_i$를 만족하는 차수 $n-1$ 이하의 다항식은 유일하다.

**증명.** 각 $i$에 대해

$$\ell_i(t)=\prod_{j\ne i}\frac{t-t_j}{t_i-t_j}$$

로 두면 $t_i$에서 모든 인수가 $1$이고 $t_j$ ($j\ne i$)에서는 분자의 한 인수가 $0$이다. 따라서 $p(t)=\sum_i y_i\ell_i(t)$는 조건을 만족한다. 두 해의 차는 차수 $n-1$ 이하에 서로 다른 근이 $n$개이므로 영다항식이다. 대안으로 $V_{ij}=t_i^{j-1}$의 Vandermonde 행렬을 구성하면 $Vc=y$이며, 03의 공식 $\det V=\prod_{i<j}(t_j-t_i)\ne0$으로 존재와 유일성을 얻는다. $\square$

차수 상한이 $n-1$이라는 조건이다. 예를 들어 $(0,0),(1,1),(2,4)$에서 차수 $1$ 이하의 해는 없고, 차수 $2$인 해는 $t^2$이다. 같은 입력값에 서로 다른 출력값이 주어지면 함수로 동시에 보간할 수 없다. 같은 점의 반복은 동일한 방정식을 다시 부과하므로 독립 조건을 늘리지 않는다.

**예제 7.3 (원문의 네 점 보간).** $(1,3),(2,-2),(3,-5),(4,0)$에서 $p(t)=a_0+a_1t+a_2t^2+a_3t^3$라 하자. 첨가행렬을 행 소거하면

$$
\left[\begin{array}{rrrr|r}1&1&1&1&3\\1&2&4&8&-2\\1&3&9&27&-5\\1&4&16&64&0\end{array}\right]
\longrightarrow
\left[\begin{array}{rrrr|r}1&1&1&1&3\\0&1&3&7&-5\\0&2&8&26&-8\\0&3&15&63&-3\end{array}\right]
\longrightarrow
\left[\begin{array}{rrrr|r}1&1&1&1&3\\0&1&3&7&-5\\0&0&2&12&2\\0&0&0&6&6\end{array}\right].
$$

첫 화살표에서는 첫 행을 아래 세 행에서 뺐다. 둘째 화살표에서는 둘째 행의 $2,3$배를 각각 셋째·넷째 행에서 빼고, 갱신한 셋째 행의 $3$배를 넷째 행에서 뺐다. 아래에서부터 풀면 $a_3=1$, $2a_2+12=2$에서 $a_2=-5$, $a_1-15+7=-5$에서 $a_1=3$, 마지막으로 $a_0=4$다. 따라서 $p(t)=4+3t-5t^2+t^3$이고, 대입하면 $(p(1),p(2),p(3),p(4))=(3,-2,-5,0)$이다.

### 7.6.2. 과잉결정 다항식 적합

$m$개 자료에 차수 $d$ 이하의 다항식을 적합할 때

$$
X_{ij}=t_i^{j-1}\ (1\le i\le m,\ 1\le j\le d+1),\qquad
a=(a_0,\ldots,a_d)^T,\qquad (Xa)_i=p(t_i)
$$

이다. 구할 값은 $\min_a\|Xa-y\|^2$이다. 서로 다른 입력값이 $d+1$개 이상이면 $Xa=0$인 다항식은 차수보다 많은 근을 갖는다. 따라서 $a=0$이고 열은 독립이다. 역으로 서로 다른 입력값의 수가 $s\le d$이면 그 입력값들을 근으로 하는 $s$차의 비영 다항식이 있으므로 $X$의 핵이 비자명하다. 따라서 독립 열의 조건은 **서로 다른 입력값이 적어도 $d+1$개**라는 것이다. 04의 정규방정식과 06의 QR·SVD를 이용해 계수를 계산한다.

**예제 7.4 (원문의 네 점 직선 적합).** $(0,1),(1,3),(2,4),(3,4)$에서

$$
X=\begin{pmatrix}1&0\\1&1\\1&2\\1&3\end{pmatrix},\quad
y=(1,3,4,4)^T,\quad
X^TX=\begin{pmatrix}4&6\\6&14\end{pmatrix},\quad X^Ty=(12,23)^T.
$$

정규방정식의 계수행렬식은 $56-36=20$이므로

$$(X^TX)^{-1}=\tfrac1{10}\begin{pmatrix}7&-3\\-3&2\end{pmatrix},\qquad
\hat a=\tfrac1{10}(84-69,-36+46)^T=(3/2,1)^T.$$

따라서 $\hat p(t)=3/2+t$이다. 잔차는 $(-1/2,1/2,1/2,-1/2)^T$이고 그 합과 $t_i$로 가중한 합이 각각 $0$이므로 $X^Tr=0$이다. 잔차제곱합은 $1$이다.

**예제 7.5 (세 점 직선 적합).** $(0,1),(1,2),(2,2)$에서 $X^TX=\begin{pmatrix}3&3\\3&5\end{pmatrix}$, $X^Ty=(5,6)^T$이다. 둘째 식에서 첫째 식을 빼면 $2a_1=1$이고 첫째 식에 대입하면 $a_0=7/6$이다. 잔차는 $(-1/6,1/3,-1/6)^T$이고 $X^Tr=0$, 잔차제곱합은 $1/6$이다.

| 항목 | 보간 | 최소제곱 적합 |
|---|---|---|
| 요구 조건 | 각 자료점에서 $p(t_i)=y_i$ | 자료점에서의 잔차제곱합 최소화 |
| 해 | 서로 다른 $n$개 입력에서 차수 $n-1$ 이하이면 유일 | 항상 존재하며 설계행렬의 열이 독립이면 계수가 유일 |
| 자료점 오차 | $0$ | 보간 가능한 경우 $0$, 그 밖에는 양수 |

입력값이 서로 가까우면 Vandermonde 행렬의 행들이 거의 같아질 수 있다. 가까운 두 행의 차가 작은 것은 $e_i-e_j$를 왼쪽에 곱해 확인할 수 있고, 이는 작은 특잇값이 생기는 한 원인이다. 입력을 중심화·스케일링하거나 다항식 기저를 바꾸면 같은 차수의 다항식 공간을 다른 좌표로 표현한다. 수치계산에서는 06의 QR·SVD를 사용할 수 있다. 자료점에서의 작은 오차와 새 입력에서의 예측오차는 각각 따로 평가한다.

## 7.7. 이차형식과 제약 이차최적화

### 7.7.1. 이차형식의 표현과 편극

실수 벡터공간의 이차형식은 대칭 쌍선형형식 $B$에 대해 $q(x)=B(x,x)$로 표현되는 함수다. 쌍선형성을 적용하면

$$
\begin{aligned}
q(ax)&=a^2q(x),\\
q(au+bv)&=a^2q(u)+b^2q(v)+2ab B(u,v),\\
B(u,v)&=\tfrac12[q(u+v)-q(u)-q(v)].
\end{aligned}
$$

마지막 식은 $q(u+v)$에서 두 교차항이 대칭성으로 같은 값이라는 데서 나온다. 세 벡터에도 같은 전개를 적용하면

$$
q(u+v+w)=q(u+v)+q(v+w)+q(u+w)-q(u)-q(v)-q(w).
$$

실제로 오른쪽을 전개하면 $q(u),q(v),q(w)$가 각각 한 번씩 남고, 교차항 $2B(u,v),2B(v,w),2B(u,w)$도 한 번씩 남는다.

$\mathbb R^n$에서 $S_{ij}=B(e_i,e_j)$로 정의하면 $S=S^T$이고 $q(x)=x^TSx$이다. 편극으로 $q$에서 $B$를 복원할 수 있으므로 이 대칭행렬은 유일하다. 예를 들어

$$
a_1x_1^2+a_2x_2^2+2a_3x_1x_2
=x^T\begin{pmatrix}a_1&a_3\\a_3&a_2\end{pmatrix}x
$$

이고, 3변수에서는

$$
a_1x_1^2+a_2x_2^2+a_3x_3^2+2a_4x_1x_2+2a_5x_1x_3+2a_6x_2x_3
=x^T\begin{pmatrix}a_1&a_4&a_5\\a_4&a_2&a_6\\a_5&a_6&a_3\end{pmatrix}x.
$$

임의의 실수 정사각행렬 $A$에서는 스칼라 $x^TAx$를 전치해 $x^TA^Tx$와 같음을 얻으므로 $S=(A+A^T)/2$만이 이차형식에 기여한다. 예를 들어 $A=\begin{pmatrix}0&2\\0&0\end{pmatrix}$의 고윳값은 모두 $0$이지만 $q(x)=2x_1x_2$의 단위원 위 극값은 $1,-1$이다. 그 값들은 대칭부분 $S=\begin{pmatrix}0&1\\1&0\end{pmatrix}$의 고윳값이다.

### 7.7.2. 단위구 제약과 일반화 고윳값

$S=S^T$에서 $x^Tx=1$이라 하자. 05의 스펙트럼 정리에 의해 $S=Q\Lambda Q^T$이고 $w=Q^Tx$도 단위벡터다. 따라서

$$x^TSx=\sum_i\lambda_i w_i^2,\qquad \sum_i w_i^2=1.$$

이 가중평균의 최대와 최소는 최대·최소 고윳값이다. 최대를 달성하려면 최대 고윳값보다 작은 고윳값에 해당하는 좌표가 모두 $0$이어야 한다. 따라서 최대점은 최대 고유공간의 모든 단위벡터다. 최소점도 같은 방식으로 판정한다.

라그랑주 조건도 같은 고유방정식을 준다. 단위구 위에서 가능한 접선 방향은 $v$ 중 $x^Tv=0$인 방향들이다. 실제로 $\gamma(t)=(x+tv)/\|x+tv\|$는 구 위에 있고 $\gamma'(0)=v$이다. 제약 극값에서는 $2v^TSx=0$이 모든 접선 방향에서 성립하므로 $Sx\in\operatorname{span}(x)$이다. 즉, 어떤 $\lambda$에 대해 $Sx=\lambda x$이고 이 식에 $x^T$를 곱하면 목적함수값이 $\lambda$이다. 이는 $\mathcal L=x^TSx-\lambda(x^Tx-1)$의 정지조건과 일치한다. 후보 중 전역 최댓값·최솟값의 판정은 위 가중평균으로 얻는다.

**예제 7.6 (원문의 제약 극값).** $x^2+y^2=1$에서 $5x^2+4xy+5y^2$를 최적화한다. $S=\begin{pmatrix}5&2\\2&5\end{pmatrix}$의 고유방정식은 $(5-\lambda)^2-4=0$이므로 고윳값은 $7,3$이다. 각각 $(1,1)^T/\sqrt2$, $(-1,1)^T/\sqrt2$가 단위 고유벡터다. 따라서 최대값은 $7$, 최대점은 $\pm(1,1)^T/\sqrt2$이고, 최소값은 $3$, 최소점은 $\pm(-1,1)^T/\sqrt2$이다. 예를 들어 최대점에서는 $xy=1/2$이므로 $5+4(1/2)=7$이다.

양의 정부호 $S$의 등위면 $x^TSx=c>0$은 $Q$ 좌표에서 $\sum_i w_i^2/(c/\lambda_i)=1$이다. 따라서 $i$번째 반축 길이는 $\sqrt{c/\lambda_i}$이고, 큰 고윳값 방향은 더 짧은 반축에 대응한다. 제약이 $x^TBx=1$, $B\succ0$이면 $z=B^{1/2}x$로 바꾸어 $\|z\|=1$에서 $z^TB^{-1/2}SB^{-1/2}z$를 최적화한다. 이 행렬의 극단 고윳값과 고유공간이 극값과 극값점을 주며, 원래 좌표에서는 $Sx=\lambda Bx$이다. 05 §5.7의 동시 합동대각화와 06 §6.6의 일반화 Rayleigh 몫이 이 치환의 근거다.

### 7.7.3. 무제약 이차함수의 최소점

**정리 7.7.** $S=S^T$에 대해 $f(x)=\tfrac12x^TSx-b^Tx+c$라 하자.

- $S\succeq0$이고 $b\in\operatorname{im}S$이면 최소점의 집합은 $\{x:Sx=b\}$이다. 특히 $S\succ0$이면 유일한 최소점은 $S^{-1}b$이다.
- $S\succeq0$이고 $b\notin\operatorname{im}S$이거나, $S$가 음의 고윳값을 가지면 $f$는 아래로 유계가 아니다.

**증명.** $Sx_0=b$이면 $x=x_0+h$를 대입해 교차항 $h^TSx_0-b^Th$를 소거할 수 있다. 따라서

$$f(x_0+h)=f(x_0)+\tfrac12h^TSh.$$

$S\succeq0$이면 이 값이 최소가 될 조건은 $S^{1/2}h=0$, 즉 $Sh=0$이다. 따라서 모든 최소점은 $Sx=b$를 만족한다. $b\notin\operatorname{im}S=(\ker S)^\perp$이면 $b^Tv>0$인 $v\in\ker S$를 택할 수 있고, $f(tv)=c-tb^Tv\to-\infty$이다. 음의 고윳값의 고유벡터 $v$가 있으면 $f(tv)=\tfrac12t^2v^TSv-tb^Tv+c$에서 음의 이차항이 지배하므로 역시 $-\infty$로 간다. $\square$

### 7.7.4. 선형 등식제약과 KKT 선형계

**정리 7.8.** $S=S^T$, $C\in\mathbb R^{m\times n}$가 최대 행계수이고 $Cx=d$라 하자. $f(x)=\tfrac12x^TSx-b^Tx+c$를 최소화할 때, 모든 $h\in\ker C$에서 $h^TSh\ge0$이면 최소점의 필요충분조건은 어떤 $\lambda\in\mathbb R^m$에 대해

$$
\begin{pmatrix}S&C^T\\C&0\end{pmatrix}
\begin{pmatrix}x\\\lambda\end{pmatrix}
=\begin{pmatrix}b\\d\end{pmatrix}
$$

가 성립하는 것이다. $h\in\ker C\setminus\{0\}$에서 $h^TSh>0$이면 위 계수행렬이 가역이므로 해가 존재하고 최소점이 유일하다.

**증명.** 가능점 $x$에서 모든 $h\in\ker C$에 대해 직선 $x+th$ 전체가 제약을 만족한다. 최소점이라면 이 직선에서 $t=0$의 도함수가 $0$이므로 $(Sx-b)^Th=0$이다. 따라서 $Sx-b\in(\ker C)^\perp=\operatorname{im}C^T$이고, $Sx-b=-C^T\lambda$로 쓸 수 있다. 이 식과 $Cx=d$를 합치면 위 선형계다.

역으로 그 선형계의 해 $x$에 대해 다른 가능점은 $x+h$, $h\in\ker C$로 표현된다. 정확한 이차 전개를 사용하면

$$f(x+h)-f(x)=(Sx-b)^Th+\tfrac12h^TSh
=-\lambda^TCh+\tfrac12h^TSh=\tfrac12h^TSh\ge0.$$

따라서 $x$가 최소점이다. 마지막으로 계수행렬의 핵에 $(u,v)$가 있으면 $Cu=0$이고 $Su+C^Tv=0$이다. 두 번째 식의 왼쪽에서 $u^T$를 곱하면 $u^TSu=0$이다. $\ker C$에서의 양의 정부호성으로 $u=0$이고, $C^T$가 단사이므로 $C^Tv=0$에서 $v=0$이다. 계수행렬은 정사각이므로 가역이다. $\square$

가능점 $x_0$와 $\ker C$의 정규직교기저를 열로 갖는 $Z$를 택하면, 모든 가능점은 $x=x_0+Zz$다. $f(x_0+Zz)$의 Hessian은 $Z^TSZ$이고 정지조건은

$$Z^TSZz=Z^T(b-Sx_0).$$

이는 제약을 만족하는 방향의 곡률을 직접 검사하는 식이다. $Z$가 빈 행렬이면 가능점은 $x_0$ 하나다. $Z^TSZ$가 특이하거나 부정치일 때의 존재 여부는 이 축소 이차함수에 정리 7.7을 적용해 결정할 수 있다.

**예제 7.7.** $x_1+x_2=1$에서 $f(x)=\tfrac12(x_1^2+4x_2^2)$를 최소화한다. KKT 식은 $x_1+\lambda=0$, $4x_2+\lambda=0$, $x_1+x_2=1$이다. 처음 두 식에서 $x_1=4x_2$이므로 $x=(4/5,1/5)^T$, $\lambda=-4/5$다. $\ker C$의 벡터는 $(s,-s)^T$이고 목적함수의 증가는 $5s^2/2$이므로 유일한 최소점이다. 원래 값을 대입하면 최소값은 $2/5$이다.

## 연습문제와 풀이

### 문제 1. 역행렬과 로그행렬식

$d(X^{-1})$와 $d\log\det X$의 정의역과 공식을 구하고 $X(t)=\operatorname{diag}(2+t,3)$에서 $t=0$일 때 검산하라.

**풀이.** 역행렬의 미분은 가역행렬에서 $d(X^{-1})=-X^{-1}(dX)X^{-1}$이다. 실수 로그행렬식은 $\det X>0$인 곳에서 $d\log\det X=\operatorname{tr}(X^{-1}dX)$이다. $X'(0)=\operatorname{diag}(1,0)$이므로 첫 공식은 $\operatorname{diag}(-1/4,0)$을, 둘째 공식은 $1/2$를 준다. 각각 $\operatorname{diag}((2+t)^{-1},1/3)$과 $\log(3(2+t))$를 직접 미분해도 같다.

### 문제 2. Gram 함수의 야코비안

$Y=X^TX$에서 열 우선 야코비안을 구하고 각 인수의 크기를 확인하라.

**풀이.** $X,H:m\times n$에서 $DY(X)[H]=H^TX+X^TH$이다. 따라서

$$
\operatorname{vec}(DY(X)[H])
=\big[(X^T\otimes I_n)K_{m,n}+I_n\otimes X^T\big]\operatorname{vec}H.
$$

$X^T$가 $n\times m$이므로 두 Kronecker 행렬은 각각 $n^2\times mn$이고, $K_{m,n}$은 $mn\times mn$이다. 따라서 전체 야코비안은 $n^2\times mn$이다.

### 문제 3. 원문의 보간 문제

1. $(0,-1),(1,2),(-1,0)$을 지나는 이차다항식을 구하라.
2. $(-1,-2),(0,-4),(1,0),(2,16)$을 지나는 삼차다항식을 구하라.

**풀이.** 첫째 문제에서 $p(t)=a+bt+ct^2$라 하면 $a=-1$, $b+c=3$, $-b+c=1$이다. 두 식을 더해 $c=2$, 대입해 $b=1$이다. 따라서 $p(t)=2t^2+t-1$이다. 둘째 문제에서 $p(t)=a+bt+ct^2+dt^3$라 두면 $a=-4$이고 $t=\pm1$의 조건은 $b+c+d=4$, $-b+c-d=2$이다. 따라서 $c=3$, $b+d=1$이다. $t=2$에서는 $-4+2b+12+8d=16$이므로 $b+4d=4$이다. 이를 빼면 $d=1,b=0$이므로 $p(t)=t^3+3t^2-4$이다.

### 문제 4. 원문의 최소제곱 적합

1. $(0,0),(2,-1),(3,4)$에 직선을 적합하라.
2. $(1,6),(2,1),(-1,5),(-2,2)$에 이차다항식을 적합하라.

**풀이.** 첫째 문제의 정규방정식은

$$\begin{pmatrix}3&5\\5&13\end{pmatrix}\begin{pmatrix}a\\b\end{pmatrix}=\begin{pmatrix}3\\10\end{pmatrix}.$$

첫 식의 $5$배를 둘째 식의 $3$배에서 빼면 $14b=15$이고 $a=-11/14$이다. $\hat p(t)=(-11+15t)/14$이고 잔차는 $(11,-33,22)^T/14$다. 잔차의 합은 $0$, 입력값과의 내적도 $(-66+66)/14=0$이다.

둘째 문제의 정규방정식은

$$
\begin{pmatrix}4&0&10\\0&10&0\\10&0&34\end{pmatrix}
\begin{pmatrix}a\\b\\c\end{pmatrix}
=\begin{pmatrix}14\\-1\\23\end{pmatrix}.
$$

둘째 식에서 $b=-1/10$이다. 첫째 식에서 $a=(14-10c)/4$이고, 이를 셋째 식에 대입하면 $35+9c=23$이다. 따라서 $\hat p(t)=41/6-t/10-4t^2/3$이다. 적합값은 $(27/5,13/10,28/5,17/10)^T$, 잔차는 $(3/5,-3/10,-3/5,3/10)^T$이다. 이 잔차와 $1,t,t^2$ 열의 내적은 모두 $0$이다. 두 문제 모두 서로 다른 입력의 수가 요구 차원 이상이므로 계수가 유일하다.

### 문제 5. 원문의 두 제약 극값 문제

1. $x^2+y^2=1$에서 $4x^2+2y^2$의 극값과 극값점을 구하라.
2. $x^2+y^2+z^2=1$에서 $x^2-3y^2+8z^2$의 극값과 극값점을 구하라.

**풀이.** 첫째 식은 $2+2x^2$로 쓰인다. 최대 $4$는 $(\pm1,0)$, 최소 $2$는 $(0,\pm1)$에서 달성된다. 둘째 식의 값은 가중치 $x^2,y^2,z^2$를 갖는 $1,-3,8$의 가중평균이다. 최대 $8$이 되려면 $x=y=0$이어야 하므로 $(0,0,\pm1)$이고, 최소 $-3$이 되려면 $x=z=0$이어야 하므로 $(0,\pm1,0)$이다.

## 원문 주제의 위치

| 원문 내용 | 개정 위치 |
|---|---|
| vec, vech, 교환·복제·제거행렬과 대각합 공식 | §7.1 |
| 성분 미분, 극좌표, 그래디언트·야코비안의 배열 | §7.2–§7.4 |
| 역행렬, 여인수와 행렬식, 대칭 제약, log-det | §7.3–§7.4 |
| Hessian, Newton 예제, 최소제곱 미분 | §7.5 |
| 네 점 보간, 세 점·네 점 직선 적합, 다항식 일반화 | §7.6 |
| 이차형식 항등식과 표현, 단위구 극값, 무제약 이차최적화 | §7.7 |
| 기존 연습문제 전체 | 연습문제 1–5 및 풀이 |

## 참고문헌

- Kaare Brandt Petersen and Michael Syskind Pedersen, *The Matrix Cookbook* (2012), 행렬 미분·구조화된 행렬의 미분. [DTU 공개본](https://www2.imm.dtu.dk/pubdb/pubs/3274-full.html)
- Stephen Boyd and Lieven Vandenberghe, *Convex Optimization*, 볼록함수와 등식제약 최적화. [Stanford 공개 교재](https://web.stanford.edu/~boyd/cvxbook/)
