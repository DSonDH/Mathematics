# 7. 행렬미적분과 최적화

> **공통 표기.** 유한차원 벡터공간, 체 $F=\mathbb R$ 또는 $\mathbb C$를 기본으로 한다. 벡터는 열벡터이며 $A^*=\overline A^T$이다. 실수에서는 $A^*=A^T$이다. 내적은 두 번째 인수에 선형인 $\langle u,v\rangle=u^*v$를 사용한다. $r(A)=\operatorname{rank}A$, $\operatorname{Col}(A)=\operatorname{im}A$로 쓴다.

## 전체 학습 순서

[1. 대수구조와 벡터공간](linear_algebra_01_VectorSpaces.md) · [2. 선형사상과 계수](linear_algebra_02_LinearMapsAndRank.md) · [3. 행렬식과 행렬 연산](linear_algebra_03_DeterminantsAndMatrixOperations.md) · [4. 내적과 정사영](linear_algebra_04_InnerProductsAndProjections.md) · [5. 고윳값과 대각화](linear_algebra_05_EigenvaluesAndSpectralTheory.md) · [6. 양정치성과 행렬분해](linear_algebra_06_DefinitenessAndFactorizations.md) · [7. 행렬미적분과 최적화](linear_algebra_07_MatrixCalculusAndOptimization.md) · [8. 통계학과 데이터 분석](linear_algebra_08_StatisticsAndDataAnalysis.md)

TODO: 개념 추가: 볼록함수와 제약 이차최적화

## 7.1. 벡터화와 Kronecker 곱

$\operatorname{vec}X$는 $X$의 열을 순서대로 쌓는 열벡터다. 모든 미분은 이 열 우선 규약과 일관되도록 정의한다.

$$\operatorname{vec}(AXB)=(B^T\otimes A)\operatorname{vec}X.$$

**증명.** $X$의 $j$열을 $x_j$라 하면 $AXB$의 $k$열은 $\sum_j b_{jk}Ax_j$다. 오른쪽 Kronecker 곱의 $k$번째 블록도 같다. $\square$

따라서 $\operatorname{vec}(AX)=(I\otimes A)\operatorname{vec}X$, $\operatorname{vec}(XB)=(B^T\otimes I)\operatorname{vec}X$이며 $\operatorname{tr}(A^TB)=\operatorname{vec}(A)^T\operatorname{vec}(B)$이다. 예컨대 실수에서 $\operatorname{tr}(AZ^TBZC)=\operatorname{vec}(Z)^T((CA)^T\otimes B)\operatorname{vec}(Z)$이다. 전치하여 $CA\otimes B^T$로 써도 같은 스칼라다.

대칭행렬에 대해 $\operatorname{vech}X$는 하삼각 부분을 열 우선으로 쌓는다. $D_n$을 복제행렬이라 하면 $\operatorname{vec}X=D_n\operatorname{vech}X$이다. $K_{m,n}$은 $\operatorname{vec}(X^T)=K_{m,n}\operatorname{vec}X$ ($X\in\mathbb R^{m\times n}$)로 정의하는 교환행렬이다. $K_{m,n}^{-1}=K_{n,m}=K_{m,n}^T$이며 $m\ne n$일 때 일반적으로 대칭이 아니다. $A\in\mathbb R^{m\times p}$, $B\in\mathbb R^{n\times q}$이면 $K_{n,m}(A\otimes B)=(B\otimes A)K_{q,p}$이다. 이는 표준기저 텐서의 순서를 교환하는 작용을 비교하여 확인한다.

### Vec, vech 및 교환행렬의 상세한 성분별 정의

$X=(x_{ij})\in\mathbb R^{m\times n}$의 원소 $x_{ij}$는 $\operatorname{vec}X$의 $i+(j-1)m$번째 성분에 위치한다. 예를 들어

$$X=\begin{pmatrix}a&b&c\\d&e&f\end{pmatrix},\quad\operatorname{vec}X=(a,d,b,e,c,f)^T,\quad\operatorname{vec}X^T=(a,b,c,d,e,f)^T.$$

따라서 교환행렬 $K_{m,n}$은 표준기저의 $i+(j-1)m$번째 원소를 $j+(i-1)n$번째 위치로 보낸다. 순열행렬이므로 역은 전치이고, 두 번 전치하면 $K_{n,m}K_{m,n}=I$이다. $m=n$이면 $K_{n,n}$이 대칭이고 제곱이 항등이지만, 직사각에서는 일반적으로 $K_{m,n}\ne K_{n,m}$이다. 예를 들어 $K_{2,3}$은 위 벡터의 성분 순서를 $(1,3,5,2,4,6)$으로 바꾸며 이를 동일하게 두 번 수행하면 원래 순서가 되지 않는다.

**교환항등식 증명.** $x\in F^p,y\in F^q$에 대해 $K_{q,p}(x\otimes y)=y\otimes x$이다. 따라서

$$K_{n,m}(A\otimes B)(x\otimes y)=K_{n,m}(Ax\otimes By)=By\otimes Ax=(B\otimes A)K_{q,p}(x\otimes y).$$

각 $x,y$를 표준기저에서 고르면 텐서곱의 표준기저를 이루므로 두 행렬의 작용이 같고 $K_{n,m}(A\otimes B)=(B\otimes A)K_{q,p}$이다. 오른쪽에 $K_{p,q}$를 곱하면 $B\otimes A=K_{n,m}(A\otimes B)K_{p,q}$이다.

대칭행렬 $S=\begin{pmatrix}a&b&c\\b&d&e\\c&e&f\end{pmatrix}$의 열 우선 $\operatorname{vech}S=(a,b,c,d,e,f)^T$이다. $\operatorname{vec}S=(a,b,c,b,d,e,c,e,f)^T$이므로 $D_3$는 두 번 등장하는 비대각원소에 해당하는 위치를 복제한다. 일반 $D_n$의 크기는 $n^2\times n(n+1)/2$이며 열들이 독립이다. 예컨대 $D_2=\begin{pmatrix}1&0&0\\0&1&0\\0&1&0\\0&0&1\end{pmatrix}$이다. 반대로 제거행렬 $L_n$은 $\operatorname{vec}S$에서 하삼각 원소만 취하여 $\operatorname{vech}S$로 보내며 $L_nD_n=I$이다. 대칭 제약이 있는 행렬의 미분과 공분산행렬의 매개변수화에서 사용된다.

## 7.2. 미분의 정의와 표기

이 장은 실수 공간을 가정한다. $f:\mathbb R^n\to\mathbb R$의 그래디언트는 열벡터 $\nabla f$이며 $df=(\nabla f)^Tdx$이다. $g:\mathbb R^n\to\mathbb R^m$의 Jacobian은 $J_g=(\partial g_i/\partial x_j)_{ij}$이며 $dg=J_gdx$이다. 연쇄법칙은 $J_{g\circ h}=J_g(h(x))J_h(x)$이다.

스칼라 함수 $f(X)$의 행렬 그래디언트 $G$는 $df=\operatorname{tr}(G^TdX)$를 만족하는 같은 크기의 행렬이다. 행렬 함수 $Y(X)$의 Jacobian은 $d\operatorname{vec}Y=J\,d\operatorname{vec}X$로 정의한다. $Y$가 $m\times n$, $X$가 $p\times q$이면 $J$는 $mn\times pq$이다.

### 선형 근사로서의 미분

미분 가능하다는 것은 작은 변화 $h$에 대해 $g(x+h)=g(x)+J_g(x)h+o(\|h\|)$인 선형사상이 존재한다는 뜻이다. $J_g(x)$는 이 사상의 표준기저 표현이다. 입력과 출력이 각각 $n,m$차원일 때 Jacobian의 행은 출력 성분, 열은 입력 성분에 대응한다. 벡터 미적분에서 분자 배열과 분모 배열 규약을 혼용하면 전치가 발생하므로 이 노트는 이 정의를 기준으로 한다.

**예제 (극좌표).** $g(r,\theta)=(r\cos\theta,r\sin\theta)^T$이면

$$J_g=\begin{pmatrix}\cos\theta&-r\sin\theta\\\sin\theta&r\cos\theta\end{pmatrix},\quad\det J_g=r(\cos^2\theta+\sin^2\theta)=r.$$

좌표변환이 적절한 영역에서 일대일이고 $r>0$이면 면적요소는 $dx\,dy=|\det J_g|dr\,d\theta=r\,dr\,d\theta$이다. Jacobian 행렬 자체와 그 행렬식인 Jacobian determinant를 구별한다.

**행렬함수의 성분별 미분.** 스칼라 $t$에 의존하는 $A(t)=(a_{ij}(t))$의 미분은 $A'(t)=(a_{ij}'(t))$이다. 예를 들어 $A(t)=\begin{pmatrix}t^2&2t\\3t&t^3\end{pmatrix}$이면 $A'(t)=\begin{pmatrix}2t&2\\3&3t^2\end{pmatrix}$이다. 곱 $(AB)_{ij}=\sum_k a_{ik}b_{kj}$의 미분으로 $(AB)'=A'B+AB'$이다. 행렬 곱에서는 순서를 유지해야 한다. $A^2$의 미분은 $A'A+AA'$이며 일반적으로 $2AA'$가 아니다.

## 7.3. 기본 행렬미분 공식

> FIXME:
>**행렬 미분의 정의**  
>행렬 $A(x) = (a_{ij}(x))_{m \times n}$에 대해, $x$에 대한 미분은 각 성분을 미분한 행렬로 정의된다:
>
>$$\frac{dA}{dx} = \left(\frac{da_{ij}}{dx}\right)_{m 
>\times n}$$
>
>**예**:
>
>$$A(x) = \begin{pmatrix} x^2 & 2x \\ 3x & x^3 \end{pmatrix} \Rightarrow \frac{dA}{dx} = \begin{pmatrix} 2x & 
>2 \\ 3 & 3x^2 \end{pmatrix}$$
>
>* $\frac{d(A + B)}{dx} = \frac{dA}{dx} + \frac{dB}{dx}$
>* $\frac{d(cA)}{dx} = c\frac{dA}{dx}$ (상수 $c$)
>* $\frac{d(AB)}{dx} = \frac{dA}{dx}B + A\frac{dB}{dx}$ (곱의 미분법칙)
>
>**스칼라를 행렬로 미분**  
>스칼라 함수 $f(X)$를 $m \times n$ 행렬 $X = (x_{ij})$로 미분하면, 각 성분에 대한 편미분을 모은 $m \times n$ 행렬이 된다:
>
>$$\frac{\partial f}{\partial X} = \begin{pmatrix}
>\frac{\partial f}{\partial x_{11}} & \frac{\partial f}{\partial x_{12}} & \cdots & \frac{\partial f}{\partial x_{1n}} \\
>\frac{\partial f}{\partial x_{21}} & \frac{\partial f}{\partial x_{22}} & \cdots & \frac{\partial f}{\partial x_{2n}} \\
>\vdots & \vdots & \ddots & \vdots \\
>\frac{\partial f}{\partial x_{m1}} & \frac{\partial f}{\partial x_{m2}} & \cdots & \frac{\partial f}{\partial x_{mn}}
>\end{pmatrix}$$
>
>**예제**: $f(X) = \text{tr}(X)$일 때
>
>$$\frac{\partial \text{tr}(X)}{\partial X} = I$$
>
>**예제**: $f(X) = \text{tr}(AX)$일 때 ($A$는 상수 행렬)
>
>$$\frac{\partial \text{tr}(AX)}{\partial X} = A^T$$
>
>**예제**: $f(X) = \text{tr}(X^TAX)$일 때 ($A$는 대칭행렬)
>
>$$\frac{\partial \text{tr}(X^TAX)}{\partial X} = 2AX$$
>
>#### 12.6.1. 역행렬의 미분
>
>정칙행렬 $A(t)$에 대해:
>
>$$\frac{d A^{-1}}{dt} = -A^{-1}\frac{dA}{dt}A^{-1}$$
>
>**증명**: $AA^{-1} = I$를 $t$로 미분하면:
>
>$$\frac{dA}{dt}A^{-1} + A\frac{dA^{-1}}{dt} = 0$$
>
>따라서:
>
>$$\frac{dA^{-1}}{dt} = -A^{-1}\frac{dA}{dt}A^{-1}$$
>
>#### 12.6.2. 대각합의 미분
>
>* $\frac{\partial}{\partial A}\text{tr}(A) = I$
>* $\frac{\partial}{\partial A}\text{tr}(AB) = B^T$
>  - $X=X^T$로 제한하면 Frobenius 내적에 대한 대칭공간의 그래디언트는 $(B+B^T)/2$이다. 독립적인 $\operatorname{vech}X$ 좌표의 미분에서는 비대각성분이 두 번 기여한다.
>* $\frac{\partial}{\partial A}\text{tr}(ABA^T) = A(B + B^T)$
>* $\frac{\partial}{\partial A}\text{tr}(A^2) = 2A^T$
>
>#### 12.6.3. 행렬에 대한 행렬의 미분
>
>실수 행렬 $X\in\mathbb R^{p\times q}$와 $Y\in\mathbb R^{m\times n}$에 대해 열 우선 벡터화 규약을 고정한다.
>
>$$J=\frac{\partial\operatorname{vec}Y}{\partial(\operatorname{vec}X)^T}\in\mathbb R^{mn\times pq},\quad d\operatorname{vec}Y=J\,d\operatorname{vec}X.$$
>
>행렬의 미분은 본래 선형사상 $H\mapsto DY[X](H)$이며 $J$는 그 좌표 표현이다. $d(AXB)=A(dX)B$와 벡터화 항등식으로 다음을 얻는다.
>
>| 함수 $Y$ | 미분 $dY$ | 열 우선 야코비 행렬 |
>|---|---|---|
>| $AX$, $A:m\times p$ | $A\,dX$ | $I_q\otimes A$ |
>| $XB$, $B:q\times n$ | $(dX)B$ | $B^T\otimes I_p$ |
>| $X^2$, $X:n\times n$ | $(dX)X+X\,dX$ | $X^T\otimes I_n+I_n\otimes X$ |
>| $X^TX$, $X:p\times q$ | $(dX)^TX+X^T dX$ | $(X^T\otimes I_q)K_{p,q}+I_q\otimes X^T$ |
>
>**증명 예시.**
>
>$$\operatorname{vec}(d(X^2))=\operatorname{vec}((dX)X)+\operatorname{vec}(X\,dX)=(X^T\otimes I+I\otimes X)\operatorname{vec}(dX).$$
>
>스칼라 함수의 그래디언트는 $df=\operatorname{tr}((\nabla_X f)^T dX)$로 정의한다. 예를 들어
>
>$$d\operatorname{tr}(X^TX)=\operatorname{tr}((dX)^TX+X^TdX)=2\operatorname{tr}(X^TdX)\implies \nabla_X f=2X.$$
>
>#### 12.6.4. 행렬식의 미분
>
>정칙행렬 $A(t)$에 대해:
>
>$$\frac{d}{dt}\det(A) = \det(A) \cdot \text{tr}\left(A^{-1}
>\frac{dA}{dt}\right)$$
>
>행렬 $X$에 대한 행렬식의 미분:
>
>$$\frac{\partial \det(X)}{\partial X} = \det(X)(X^{-1})^T 
>= \det(X)X^{-T}$$
>
>#### 12.6.5. 야코비안 관련 공식
>
>행렬함수의 야코비안과 관련된 유용한 공식들:
>* $\frac{\partial (Ax)}{\partial x^T} = A$
>* $\frac{\partial (x^TAx)}{\partial x} = (A + A^T)x$
>* $\frac{\partial (b^TX^{-1}a)}{\partial X} = -X^{-T}ba^TX^{-T}$
>
>#### 12.6.7. 헤시안과 최적화
>
>$f$가 열린 정의역에서 두 번 연속 미분 가능하다고 하자. 내부 극값점의 조건은 다음과 같다.
>* **1차 필요조건**: $\nabla f(x^*) = 0$ (그래디언트가 0)
>* **정지점에서의 2차 충분조건**:
>   - 극소: 헤시안 $H_f(x^*)$가 양정치
>   - 극대: 헤시안 $H_f(x^*)$가 음정치
>   - 안장점: 헤시안이 부정치
>


| 함수 | 그래디언트 또는 미분 |
|---|---|
| $a^Tx$ | $\nabla_x=a$ |
| $x^TAx$ | $\nabla_x=(A+A^T)x$ |
| $\|Ax-b\|^2$ | $\nabla_x=2A^T(Ax-b)$ |
| $\operatorname{tr}(AX)$ | $\nabla_X=A^T$ |
| $\operatorname{tr}(X^TAX)$ | $\nabla_X=(A+A^T)X$ |
| $\operatorname{tr}(XBX^T)$ | $\nabla_X=X(B+B^T)$ |
| $\operatorname{tr}(X^2)$ | $\nabla_X=2X^T$ |
| $\|X\|_F^2$ | $\nabla_X=2X$ |

**유도.** $d(x^TAx)=(dx)^TAx+x^TAdx=((A+A^T)x)^Tdx$이다. 대각합 함수도 곱의 미분과 순환 성질을 이용해 $dX$를 마지막으로 옮긴 후 그래디언트를 읽으면 된다. 예컨대 $d\operatorname{tr}(X^TAX)=\operatorname{tr}((dX)^TAX+X^TAdX)=\operatorname{tr}(([A+A^T]X)^TdX)$이다.

대칭 $X$로 제한할 때는 독립 원소 좌표와 Frobenius 그래디언트를 구분한다. 대칭공간의 그래디언트는 비제약 그래디언트 $G$의 대칭부분 $(G+G^T)/2$이다. $\operatorname{vech}X$에 대한 그래디언트는 $D_n^T\operatorname{vec}G$이다. 비대각 원소가 두 번 기여하는 이유도 이 식에서 확인된다.

### 스칼라·벡터 미분과 곱의 미분법

열 그래디언트 규약에서 $\nabla_x(a^Tx)=a$, $\nabla_x(x^Tx)=2x$, $\nabla_x(b^TAx)=A^Tb$이다. 행 형태를 원한다면 각 그래디언트를 전치한 것이 스칼라 함수의 Jacobian이다. 벡터함수 $g(x)=Ax$는 $J_g=A$이고, $h(x)=A^Tx$의 Jacobian은 $A^T$이다. $x^TA$를 행벡터로 표현하더라도 그 전치가 $h(x)$라는 점을 명시해야 한다.

벡터함수 $u,v:\mathbb R^n\to\mathbb R^m$에 대해 $f(x)=u(x)^Tv(x)$이면 $df=(du)^Tv+u^Tdv=dx^TJ_u^Tv+u^TJ_vdx$이다. 따라서 $\nabla_x f=J_u^Tv+J_v^Tu$이다. 이 공식에 $u=x,v=Ax$를 대입하면 $Ax+A^Tx$를 얻는다.

### 최소제곱 목적함수의 상세한 전개와 Hessian

$y\in\mathbb R^n$, $A\in\mathbb R^{n\times p}$, $\beta\in\mathbb R^p$에 대해

$$L(\beta)=(y-A\beta)^T(y-A\beta)=y^Ty-y^TA\beta-\beta^TA^Ty+\beta^TA^TA\beta.$$

$y^TA\beta$는 스칼라이므로 전치하면 $\beta^TA^Ty$와 같다. 따라서 $L=y^Ty-2\beta^TA^Ty+\beta^TA^TA\beta$이다. 첫 항의 미분은 0, 두 번째는 $-2A^Ty$, 마지막은 $A^TA$가 대칭이므로 $2A^TA\beta$이다. 따라서

$$\nabla_\beta L=-2A^T(y-A\beta),\qquad H_L=2A^TA.$$

$H_L\succeq0$이므로 목적함수는 볼록하다. 정지조건은 정규방정식이며 4장에서 증명했듯이 해가 항상 존재한다. 최대 열계수이면 Hessian이 PD라서 최소점이 유일하다. 그렇지 않으면 Hessian의 핵 방향으로 목적함수가 일정하여 계수는 여러 개일 수 있다. 이 계산법과 정사영을 통한 기하학적 증명은 동일한 결과를 서로 다른 관점에서 유도한다.

## 7.4. 행렬함수의 Jacobian과 역행렬·행렬식 미분

| 함수 | 열 우선 Jacobian |
|---|---|
| $Y=AX$, $X:p\times q$ | $I_q\otimes A$ |
| $Y=XB$, $X:m\times p$ | $B^T\otimes I_m$ |
| $Y=X^2$, $X:n\times n$ | $I_n\otimes X+X^T\otimes I_n$ |
| $Y=X^TX$, $X:m\times n$ | $(I_n\otimes X^T)+(X^T\otimes I_n)K_{m,n}$ |

**유도.** $dY=A\,dX$ 또는 $dY=(dX)B$에 vec 공식 적용한다. $d(X^2)=(dX)X+X(dX)$이며 $d(X^TX)=(dX)^TX+X^T(dX)$이므로 같은 공식을 적용한다.

역행렬의 미분은 $d(XX^{-1})=0$에서

$$dX^{-1}=-X^{-1}(dX)X^{-1}.$$

따라서 $d(b^TX^{-1}a)=-b^TX^{-1}(dX)X^{-1}a$이고 $\nabla_X(b^TX^{-1}a)=-X^{-T}ba^TX^{-T}$이다.

**Jacobi 공식.** 모든 정사각행렬에서 $d\det X=\operatorname{tr}(\operatorname{adj}(X)dX)$이다. 각 행렬원소의 편미분이 해당 여인수라는 라플라스 전개에서 나온다. 가역이면

$$d\det X=\det X\operatorname{tr}(X^{-1}dX),\qquad \nabla_X\det X=\det X\,X^{-T}.$$

PD 행렬에서는 $d\log\det X=\operatorname{tr}(X^{-1}dX)$이다. 이를 다시 미분하면 방향 $H$에 대한 이계 미분은 $-\operatorname{tr}(X^{-1}HX^{-1}H)$이며 대칭 $H$에서는 0 이하이다. 따라서 log-det 함수는 PD 원뿔에서 오목하다.

### Jacobian의 실제 차원 검증 및 전치 규약

$Y=AX$ ($A:m\times p,X:p\times q$)이면 $dY=A\,dX$이다. 각 열마다 같은 $A$가 작용하므로 $J=I_q\otimes A$의 크기는 $mq\times pq$이다. $Y=XB$ ($X:m\times p,B:p\times n$)이면 $J=B^T\otimes I_m$의 크기는 $mn\times mp$이다. $Y=X^2$ ($X:n\times n$)에서는 $dY=X\,dX+(dX)X$이므로 첫 항은 $I_n\otimes X$, 둘째 항은 $X^T\otimes I_n$이다. 따라서 $J$는 $n^2\times n^2$이다. 이 공식은 원소별 편미분을 $\operatorname{vec}$의 순서에 맞게 배열한 것이며 단순한 $\partial Y/\partial X$라는 기호만으로는 배치 규약이 충분히 명시되지 않는다.

직사각 $X:m\times n$에서 $d(X^TX)=X^TdX+dX^TX$이다. 첫 번째 vec 항은 $(I_n\otimes X^T)\operatorname{vec}(dX)$, 두 번째는 $(X^T\otimes I_n)K_{m,n}\operatorname{vec}(dX)$이다. 두 Kronecker 행렬은 모두 $n^2\times mn$이고 $K$는 $mn\times mn$이다. 이처럼 각 행렬의 크기를 확인하면 잘못된 전치 및 Kronecker 인수 순서를 방지할 수 있다.

**역행렬 함수 자체의 Jacobian.** $Y=X^{-1}$이므로 $dY=-X^{-1}dX\,X^{-1}$이다. vec 공식에 의해 $J_Y=-(X^{-T}\otimes X^{-1})$이다. $f(X)=b^TX^{-1}a$의 경우 $df=-b^TX^{-1}dX\,X^{-1}a=\operatorname{tr}[-X^{-1}ab^TX^{-1}dX]$이므로 이를 $\operatorname{tr}(G^TdX)$와 비교해 $G=-X^{-T}ba^TX^{-T}$를 얻는다.

실수 행렬에서 $\log\det X$는 행렬식이 양수인 가역행렬 전부에서 정의된다. PD는 이를 보장하는 충분조건이다. 일반 가역행렬에서는 $\log|\det X|$가 정의되며, 행렬식의 부호가 가역행렬의 각 연결성분에서 일정하여 미분은 동일하게 $\operatorname{tr}(X^{-1}dX)$이다. 특이행렬에서는 이 로그함수를 정의할 수 없지만 행렬식 자체는 다항식이므로 $\nabla_X\det X=\operatorname{adj}(X)^T$가 여전히 성립한다. 하나의 스칼라 $t$에 의존하는 $A(t)$에서는 $dA=A'(t)dt$를 미분식에 대입하여 $d\det A/dt=\det A\operatorname{tr}(A^{-1}A')$를 얻는다. 이 식의 가역 조건은 원래 행렬식 미분의 존재조건이 아니라 역행렬을 이용한 표현에 필요한 조건이다.

**대칭행렬의 독립 원소 미분 예제.** $X=\begin{pmatrix}x&z\\z&y\end{pmatrix}$, 상수행렬 $B=(b_{ij})$일 때 $f=\operatorname{tr}(XB)=xb_{11}+yb_{22}+z(b_{12}+b_{21})$이다. 따라서 $\nabla_{\operatorname{vech}X}f=(b_{11},b_{12}+b_{21},b_{22})^T$이다. 행렬 자체에 대한 대칭공간 Frobenius 그래디언트는 $(B+B^T)/2$이다. 비대각 원소를 독립 스칼라로 미분한 값과 행렬 내적의 그래디언트가 2배 차이를 갖는 이유는 대칭행렬의 두 위치가 같은 변수를 나타내기 때문이다.

## 7.5. Hessian과 뉴턴 방법

두 번 연속미분 가능한 실수 함수의 Hessian은 $H_f=(\partial^2f/\partial x_i\partial x_j)$이다. Taylor 전개로 $f(x+h)=f(x)+\nabla f(x)^Th+\frac12h^TH_f(x)h+o(\|h\|^2)$이다.

내부 국소극값에서는 $\nabla f=0$이 필요하다. 정지점에서 Hessian이 PD이면 엄격한 국소극소, ND이면 엄격한 국소극대다. 부정치이면 안장점이다. PSD이나 특이하면 충분하지 않다. $x^4$와 $-x^4$는 원점에서 같은 Hessian 0이나 서로 다른 극값을 가진다.

벡터방정식 $g(x)=0$의 뉴턴 방법은 $g(x+h)\approx g(x)+J_g(x)h$를 0으로 놓고 $J_g(x_k)h_k=-g(x_k)$를 풀어 $x_{k+1}=x_k+h_k$를 얻는다. Jacobian이 가역일 때 성립한다. 최적화에서는 $g=\nabla f$로 두면 Hessian을 사용하는 Newton 단계가 된다. 전역 수렴을 보장하지 않으므로 초기값, 감쇠, 곡률 조건 등이 필요하다.

### Hessian, 곡률과 내부 극값의 논리

$H_f=(\partial^2f/\partial x_i\partial x_j)$는 그래디언트의 Jacobian이며 $f\in C^2$이면 혼합편미분 교환으로 대칭이다. 정지점에서 $g(t)=f(x+tv)$라 하면 $g'(0)=\nabla f(x)^Tv=0$, $g''(0)=v^TH_f(x)v$이다. 국소극소이면 모든 방향에 대해 $g''(0)\ge0$이 필요하고 극대이면 $\le0$이 필요하다. 정지점에서 PD이면 최소 고윳값이 $c>0$이므로 $\tfrac12h^THh\ge c\|h\|^2/2$이며 나머지항 $o(\|h\|^2)$보다 지배적이다. 따라서 충분히 작은 영이 아닌 $h$에서 $f(x+h)>f(x)$이다. 반대로 엄격한 극소라고 Hessian이 반드시 PD인 것은 아니다. $f(x)=x^4$가 반례다.

대칭 Hessian의 행렬식이 양수라고 양정치성을 판정할 수 없다. 2차원에서도 $-I_2$는 행렬식 1이지만 음정치다. 3차원에서 $\operatorname{diag}(1,-1,-1)$은 행렬식 1인 부정치다. Sylvester 판정법은 모든 선도 주행렬식이 양수인지 확인하는 것이다 (6.1절). $H=\begin{pmatrix}2&1\\1&3\end{pmatrix}$에서 첫 주행렬식 2, 전체 행렬식 5이므로 PD이다.

### Newton–Raphson 방법의 스칼라·벡터 예제

스칼라 $f(x)=0$에서 접선식을 0으로 놓으면 $x_{k+1}=x_k-f(x_k)/f'(x_k)$이다. $f(x)=x^2-2$, $x_0=1$이면 $x_1=1.5$, $x_2=17/12$이며 $\sqrt2$에 접근한다. 벡터방정식에서는 $g(x+h)\approx g(x)+J_g h$를 이용한다. $g(x,y)=(x^2+y-2,x+y^2-2)^T$라 하면 $J_g=\begin{pmatrix}2x&1\\1&2y\end{pmatrix}$이다. $(1,1)$에서 $g=0$이므로 고정점이다. 다른 초기값에서 $2x\cdot2y-1=0$이면 역이 존재하지 않아 Newton 단계를 그대로 계산할 수 없다. 실제 구현에서는 명시적 역행렬 대신 선형방정식 $J_gh=-g$를 푼다.

최적화에서 $f$가 $C^2$이고 Hessian이 PD이면 Newton 방향 $h=-H^{-1}\nabla f$는 $\nabla f^Th=-\nabla f^TH^{-1}\nabla f<0$ ($\nabla f\ne0$)인 하강 방향이다. Hessian이 부정치라면 하강이 보장되지 않고, 멀리 있는 초기점에서는 PD라도 전역 수렴을 보장하지 않는다. 감쇠 Newton 및 선형 탐색은 이러한 문제를 다룬다.


># 1. 곡선 적합 (Curve Fitting)
>## (1) 보간법 (Interpolation)
>### 1) 개념
>주어진 특정 점들을 포함하는 함수를 구하는 방법이다.
>
>정리) 좌표평면에 있는 임의의 서로 다른 $n$개의 점을 지나는 $k$차 다항함수는 유일하게 존재한다.
>FIXME: 서로 다른 \(n\)개 점을 지나는 임의의 \(k<n\)차 다항식의 존재 주장
>
>(단, $k$는 $k < n$인 자연수)
>
>### 2) 사례
>네 점 $(1,3), (2,-2), (3,-5), (4,0)$을 모두 지나는 3차 함수
>$f(x)=a_0 + a_1 x + a_2 x^2 + a_3 x^3$
>를 구한다.
>
>#### Step 1
>다음의 방정식을 세운다.
>
>$$
>\begin{pmatrix}
>1 & x_1 & x_1^2 & x_1^3 \\
>1 & x_2 & x_2^2 & x_2^3 \\
>1 & x_3 & x_3^2 & x_3^3 \\
>1 & x_4 & x_4^2 & x_4^3
>\end{pmatrix}
>\begin{pmatrix}
>a_0\\ a_1\\ a_2\\ a_3
>\end{pmatrix}
>= \begin{pmatrix}
>y_1\\ y_2\\ y_3\\ y_4
>\end{pmatrix}
>$$
>
>#### Step 2
>네 점을 대입하고 첨가행렬을 만든다.
>
>$$
>\begin{pmatrix}
>1 & 1 & 1 & 1 & 3 \\
>1 & 2 & 4 & 8 & -2 \\
>1 & 3 & 9 & 27 & -5 \\
>1 & 4 & 16 & 64 & 0
>\end{pmatrix}
>$$
>
>#### Step 3
>가우스-조단 소거법으로 푼다.
>
>$$
>\begin{pmatrix}
>1 & 1 & 1 & 1 & 3 \\
>1 & 2 & 4 & 8 & -2 \\
>1 & 3 & 9 & 27 & -5 \\
>1 & 4 & 16 & 64 & 0
>\end{pmatrix}
>\sim
>\begin{pmatrix}
>1 & 0 & 0 & 0 & 4\\
>0 & 1 & 0 & 0 & 3\\
>0 & 0 & 1 & 0 & -5\\
>0 & 0 & 0 & 1 & 1
>\end{pmatrix}
>$$
>
>#### Step 4
>$a_0=4, a_1=3, a_2=-5, a_3=1$
>따라서
>$
>f(x)=4 + 3x - 5x^2 + x^3.
>$
>
>## (2) 최소제곱법 (Least Squares)
>### 1) 개념
>특정 점들을 **정확히** 포함하는 함수가 존재하지 않을 때, 오차 제곱합이 최소가 되는 근사함수를 구하는 방법이다.
>
>정리) 방정식 $AX=B$은 일반적으로 해가 없을 수 있으나, $A^TAX = A^TB$ 방정식 (이 식을 정규방정식이라 함)을 만족하는 $X$는 항상 존재하며 이를 $AX=B$의 최소제곱해라 한다.
>
>### 2) 사례
>
>네 점 $(0,1),(1,3),(2,4),(3,4)$에 근사하는 일차함수
>$
>f(x)=a_0+a_1 x
>$
>를 구한다.
>
>#### Step 1
>
>$$
>
>AX=B
>\quad\text{with}\quad
>A=
>\begin{pmatrix}
>1 & x_1\\
>1 & x_2\\
>1 & x_3\\
>1 & x_4
>\end{pmatrix},
>\quad
>B=
>\begin{pmatrix}
>y_1\\ y_2\\ y_3\\ y_4
>\end{pmatrix}
>$$
>
>#### Step 2
>정규방정식 $A^TAX=A^TB$를 구성한다.
>
>$$
>
>A^TA=
>\begin{pmatrix}
>4 & 6\\
>6 & 14
>\end{pmatrix},
>\quad
>A^TB=
>\begin{pmatrix}
>12\\
>23
>\end{pmatrix}
>$$
>
>$$
>(A^TA)^{-1}
>= \frac1{10}
>\begin{pmatrix}
>7 & -3\\
>-3 & 2
>\end{pmatrix}
>$$
>
>#### Step 3
>$$
>X=
>\begin{pmatrix}
>a_0 \\ a_1
>\end{pmatrix} = 
>\begin{pmatrix}
>\frac{3}{2}\\
>1
>\end{pmatrix}
>$$
>
>따라서
>$f(x)=\frac{3}{2} + x$  
>완벽히 맞지 않아도 최대한 근접한 식이 완성되더라.  
>
>### 3) $n$차 일반화
>$m$개의 데이터 $(x_1,y_1), \ldots, (x_m,y_m)$에 대해  
>$n$차 다항식
>$y = a_0 + a_1x + \cdots + a_n x^n$
>을 최소제곱법으로 구하기 위해서는
>
>$AX=B$
>
>$$
>
>A=
>\begin{pmatrix}
>1 & x_1 & x_1^2 & \cdots & x_1^n\\
>1 & x_2 & x_2^2 & \cdots & x_2^n\\
>\vdots & \vdots & \vdots & & \vdots \\
>1 & x_m & x_m^2 & \cdots & x_m^n
>\end{pmatrix},
>\quad
>x=
>\begin{pmatrix}
>a_0\\ a_1\\ \vdots\\ a_n
>\end{pmatrix}
>\quad
>B=
>\begin{pmatrix}
>y_1\\ y_2\\ \vdots\\ y_m
>\end{pmatrix}
>$$
>
>으로 설정하면 된다.
>
>## (3) 두 방법의 비교
>| 구분 | 보간법 | 최소제곱법 |
>| - | - | - |
>| 목표 | 데이터를 모두 포함 | 데이터 경향을 가장 잘 설명 |
>| 데이터 수 | 적을수록 좋음 | 많아도 가능       |
>| 정밀도   | 매우 높음      | 상대적으로 낮음     |
>| 신축성   | 조절이 어려움     | 조절이 자유로움     |
>
># 2. 이차형식의 최적화 (Optimization of Quadratic Forms)
> FIXME: 	일반 행렬의 고윳값으로 이차형식의 극값을 판정
>## (1) 이차형식 (Quadratic Form)
>가환환 $K$위의 가군 $V$에 대해 다음을 만족하는 함수
>$Q:V\to K$ 을 이차형식이라 한다.
>
>1. $Q(kv)=k^2 Q(v)$
>2. $Q(u+v+w)=Q(u+v)+Q(v+w)+Q(u,w)-Q(u)-Q(v)-Q(w)$
>3. $Q(ku+lv) = k^2Q(u)+l^2Q(v)+klQ(u+v)-klQ(u)-klQ(v)$
>
>ex 1) $ \mathbb{R}^2 $ 상의 일반적인 이차형식:  
>$
>a_1 x_1^2 + a_2 x_2^2 + 2 a_3 x_1 x_2
>\Longleftrightarrow\
>(x_1\ \ x_2)
>\begin{pmatrix}
>a_1 & a_3 \\
>a_3 & a_2
>\end{pmatrix}
>\begin{pmatrix}
>x_1 \\
>x_2
>\end{pmatrix}
>$
>
>ex 2) $ \mathbb{R}^3 $ 상의 일반적인 이차형식  
>$
>a_1 x_1^2 + a_2 x_2^2 + a_3 x_3^2 + 2 a_4 x_1 x_2 + 2 a_5 x_1 x_3 + 2 a_6 x_2 x_3  \\
>\Longleftrightarrow\
>(x_1\ \ x_2\ \ x_3)
>\begin{pmatrix}
>a_1 & a_4 & a_5 \\
>a_4 & a_2 & a_6 \\
>a_5 & a_6 & a_3
>\end{pmatrix}
>\begin{pmatrix}
>x_1 \\
>x_2 \\
>x_3
>\end{pmatrix}
>$
>
>## (2) 제약된 극값 (Constrained Extremum)
>
>### 1) 개념
>
>특정 제약 조건 아래에서 함수가 갖는 최댓값 또는 최솟값을 구하는 문제이다.
>
>정리) $n\times n$ 행렬 $A$의 고윳값을 내림차순으로  
>$\lambda_1,\dots,\lambda_n,\quad |v|=1$ 라 하면  
>$v^TAv$의 최댓값과 최솟값은  
>$\lambda_1, \lambda_n$에 대응하는 단위고유벡터에서 존재한다.
>
>### 2) 사례
>제약$x^2+y^2=1$에서  
>$z=5x^2+4xy+5y^2$의 최댓값과 최솟값을 찾는다.
>
>#### Step 1
>2차형식 식에 의해,  
>$
>z = (x\ y)
>\begin{pmatrix}
>5 & 2\\
>2 & 5
>\end{pmatrix}
>\begin{pmatrix}
>x\\ y
>\end{pmatrix}
>$
>
>#### Step 2
>행렬
>
>$$
>
>A=\begin{pmatrix}
>5 & 2\\
>2 & 5
>\end{pmatrix}
>$$
>
>의 고윳값과 고유벡터를 구한다.  
>$\lambda_1=7,\quad v_1 = (1,1)$  
>$\lambda_2=3,\quad v_2 = (-1,1)$
>
>#### Step 3
>고유벡터 정규화  
>$
>\lambda_1=\frac{1}{\sqrt2}(1,1),
>\quad
>\lambda_2=\frac{1}{\sqrt2}(-1,1)
>$  
>
>#### Step 4
>$z_{\max}=7, \quad (x,y)=\frac{1}{\sqrt2}(1,1)$
>
>$z_{\min}=3,\quad (x,y)=\frac{1}{\sqrt2}(-1,1)$
>
>이는, 타원 반경이 길어짐에 따라 원과 곂치는 영역의 최대 최소 지점을 나타낸다.  
>
># 연습 문제
>1. 다음 물음에 답하시오.  
>   (1) 세 점 $(0,-1),(1,2),(-1,0)$을 지나는 이차함수를 구하시오.  
>   (2) 네 점 $(-1,-2),(0,-4),(1,0),(2,16)$을 지나는 삼차함수를 구하시오.  
>
>2. 최소제곱법을 이용하여 답하시오.  
>   (1) 네 점 $(0,0),(2,-1),(3,4)$에 근사한 일차함수를 구하시오.  
>   (2) 네 점 $(1,6),(2,1),(-1,5),(-2,2)$에 근사한 이차함수를 구하시오.
>
>3. 제약조건 $x^2+y^2=1$ 하에서 $4x^2+2y^2$의 최댓값과 최솟값을 구하고, 그 때의 $(x,y)$ 값을 각각 구하시오.
>
>4. 제약조건 $x^2+y^2+z^2=1$ 하에서 $x^2-3y^2+8z^2$의 최댓값과 최솟값을 구하고, 그 때의 $(x,y)$ 값을 각각 구하시오.
>

## 7.6. 다항식 보간과 곡선 적합

서로 다른 $t_1,\ldots,t_n$에서 $p(t_i)=y_i$인 차수 $n-1$ 이하 다항식의 계수는 Vandermonde 방정식 $Vc=y$로 구한다. $\det V\ne0$이므로 유일하다. Lagrange 표현은

$$p(t)=\sum_i y_i\prod_{j\ne i}\frac{t-t_j}{t_i-t_j}.$$

보간은 모든 자료점을 정확히 통과하는 문제이며, 최소제곱 적합은 $\sum_i(y_i-p(t_i))^2$을 최소화하는 문제다. 차수 $d$의 다항식이라면 설계행렬 $X_{ij}=t_i^{j-1}$ ($j=1,\ldots,d+1$)을 구성한다. $n>d+1$이면 보통 과잉결정 문제다. 최소제곱해는 4.6절 정규방정식 또는 6.5절 일반화역행렬을 이용한다.

**예제.** 자료 $(0,1),(1,2),(2,2)$에 직선 $a+bt$를 적합한다. $X^TX=\begin{pmatrix}3&3\\3&5\end{pmatrix}$, $X^Ty=(5,6)^T$이므로 $a=7/6$, $b=1/2$이다. 잔차는 $(-1/6,1/3,-1/6)^T$이며 $X^Tr=0$이다.

### 다항식 보간의 유일성에 대한 또 다른 증명

서로 다른 $t_1,\ldots,t_n$과 임의의 $y_1,\ldots,y_n$에 대해 차수가 **$n-1$ 이하**인 보간 다항식이 유일하다. 단순히 서로 다른 평면상의 점이라고 충분하지 않다. 동일한 $t$에서 서로 다른 $y$를 갖는 두 점은 함수로 동시에 보간할 수 없다. 더 낮은 차수 $d<n-1$의 다항식이 존재한다는 보장도 없다. 두 보간 다항식 $p,q$가 존재한다면 $p-q$의 차수는 $n-1$ 이하인데 $n$개의 서로 다른 근을 가져야 하므로 영다항식이다. Lagrange 식으로 존재성을 구성할 수 있다.

**원본 사례 (3차 보간).** 네 점 $(1,3),(2,-2),(3,-5),(4,0)$에 대해 $p(t)=a_0+a_1t+a_2t^2+a_3t^3$이라 한다. 첨가행렬은

$$\left[\begin{array}{rrrr|r}1&1&1&1&3\\1&2&4&8&-2\\1&3&9&27&-5\\1&4&16&64&0\end{array}\right].$$

첫 행을 이후 세 행에서 빼면 첫 열이 소거된다. 남은 행은 $(0,1,3,7,-5)$, $(0,2,8,26,-8)$, $(0,3,15,63,-3)$이다. 두 번째 행의 2배와 3배를 각각 세 번째와 네 번째에서 빼면 $(0,0,2,12,2)$, $(0,0,6,42,12)$이다. 네 번째에서 세 번째의 3배를 빼면 $(0,0,0,6,6)$이다. 후진대입으로 $a_3=1$, $a_2=-5$, $a_1=3$, $a_0=4$이다. 따라서

$$p(t)=4+3t-5t^2+t^3.$$

네 점에 직접 대입하여 각각 3, -2, -5, 0임을 확인할 수 있다.

**원본 사례 (직선의 최소제곱).** 네 점 $(0,1),(1,3),(2,4),(3,4)$에 대한 $a_0+a_1t$의 설계행렬은 $X=\begin{pmatrix}1&0\\1&1\\1&2\\1&3\end{pmatrix}$, $y=(1,3,4,4)^T$이다. $X^TX=\begin{pmatrix}4&6\\6&14\end{pmatrix}$, $X^Ty=(12,23)^T$이고 $(X^TX)^{-1}=\frac1{10}\begin{pmatrix}7&-3\\-3&2\end{pmatrix}$이다. 곱하면 $\hat a=(3/2,1)^T$이므로 $\hat p(t)=3/2+t$이다. 잔차는 $(-1/2,1/2,1/2,-1/2)^T$이고 합이 0이며 설명변수와의 내적 역시 $0+1/2+1-3/2=0$이다. RSS는 1이다.

일반 차수 $d$에 대해 설계행렬은

$$X=\begin{pmatrix}1&t_1&\cdots&t_1^d\\1&t_2&\cdots&t_2^d\\\vdots&\vdots&&\vdots\\1&t_n&\cdots&t_n^d\end{pmatrix},\quad a=(a_0,\ldots,a_d)^T.$$

서로 다른 $t_i$가 $d+1$개 이상이면 열이 독립이다. $Xa=0$이면 차수 $d$ 이하 다항식이 $d+1$개 이상의 근을 가지므로 영이고 $a=0$이기 때문이다. 따라서 이 조건에서는 최소제곱 계수가 유일하다.

| 항목 | 보간 | 최소제곱 적합 |
|---|---|---|
| 목적 | 모든 데이터점을 정확히 통과 | 제곱오차를 최소화 |
| 해의 조건 | 서로 다른 입력에서 차수 $n-1$ 이하이면 유일 | 최소제곱해가 항상 존재하며 최대계수에서 유일 |
| 오차 | 학습 자료에서 0 | 자료에 따라 양수일 수 있음 |
| 일반화 | 과도한 차수에서는 진동 및 과적합 가능 | 차수와 정규화 선택으로 편향-분산을 조절 |

보간의 학습오차가 0이라고 예측 정밀도가 항상 높다는 뜻은 아니다. Vandermonde 행렬은 차수가 커지거나 입력 간격이 좁으면 수치적으로 불안정할 수 있어 입력 스케일 조절, 직교다항식, QR·SVD를 사용하는 이유가 있다.

## 7.7. 제약된 이차형식과 이차최적화

$x^TAx=x^T(A+A^T)x/2$이므로 실수 이차형식에서는 대칭부분만 작용한다. $A=A^T$일 때 단위구 제약 $x^Tx=1$ 아래 $x^TAx$의 최대와 최소는 각각 최대·최소 고윳값이다 (Rayleigh 몫). Lagrange 함수 $L=x^TAx-\lambda(x^Tx-1)$의 정지 조건은 $Ax=\lambda x$이며, 고유벡터에서 목적함수값은 $\lambda$이다.

$f(x)=\frac12x^TAx-b^Tx+c$에서 $A\succ0$이면 유일한 최소점은 $A^{-1}b$이다. 완전제곱으로 $f(x)=f(A^{-1}b)+\frac12(x-A^{-1}b)^TA(x-A^{-1}b)$임을 확인한다. $A\succeq0$이고 $b\in\operatorname{im}A$이면 모든 $Ax=b$가 최소점이다. $b\notin\operatorname{im}A$이면 $\ker A$ 방향 중 $b$와 내적이 영이 아닌 방향이 존재하여 아래로 유계가 아니다. 부정치이면 음의 이차형식 방향으로 역시 아래로 유계가 아니다.

### 이차형식의 정의와 표현

실수 벡터공간의 이차형식 (quadratic form)은 어떤 대칭 쌍선형형식 $B$에 대해 $Q(x)=B(x,x)$로 표현되는 함수다. $Q(ax)=a^2Q(x)$이며 편극 항등식 $B(u,v)=\tfrac12[Q(u+v)-Q(u)-Q(v)]$으로 $B$를 복원한다. 이로부터

$$Q(au+bv)=a^2Q(u)+b^2Q(v)+ab[Q(u+v)-Q(u)-Q(v)]$$

및 $Q(u+v+w)=Q(u+v)+Q(v+w)+Q(u+w)-Q(u)-Q(v)-Q(w)$를 얻는다. 일반 환에서는 2로 나눌 수 있는지 등 가정에 따라 이차형식의 정의와 편극을 구별해야 하므로 여기서는 실수에 집중한다.

$\mathbb R^2$에서는 $Q(x)=a_1x_1^2+a_2x_2^2+2a_3x_1x_2$를 $A=\begin{pmatrix}a_1&a_3\\a_3&a_2\end{pmatrix}$로 표현한다. $\mathbb R^3$에서는

$$Q(x)=a_1x_1^2+a_2x_2^2+a_3x_3^2+2a_4x_1x_2+2a_5x_1x_3+2a_6x_2x_3=x^T\begin{pmatrix}a_1&a_4&a_5\\a_4&a_2&a_6\\a_5&a_6&a_3\end{pmatrix}x.$$

교차항의 계수를 두 위치에 반씩 분배하므로 행렬이 유일하게 대칭형으로 정해진다. 일반 행렬에서는 반대칭부분이 이차형식에 기여하지 않으므로 대칭부분만으로 충분하다.

### 제약된 극값의 실제 계산과 기하학

원본 사례 $x^2+y^2=1$에서 $z=5x^2+4xy+5y^2$를 최대화 및 최소화하자. $A=\begin{pmatrix}5&2\\2&5\end{pmatrix}$이고 특성방정식은 $(5-\lambda)^2-4=0$이다. 고윳값은 7, 3이다. 단위 고유벡터 $q_1=(1,1)^T/\sqrt2$, $q_2=(-1,1)^T/\sqrt2$를 선택한다. $w=Q^T(x,y)^T$로 좌표를 바꾸면 $w_1^2+w_2^2=1$이고 $z=7w_1^2+3w_2^2$이다. 이는 7과 3의 가중평균이므로 최대값은 7, 최소값은 3이다. 최대점은 $\pm q_1$, 최소점은 $\pm q_2$이다. 원본과 달리 부호가 반대인 두 점도 포함해야 한다.

일반적으로 최대 고윳값이 중복되면 최대점은 최대 고유공간의 모든 단위벡터이고, 최소값도 동일한 논리다. 등위곡선 $x^TAx=c$에서 $A\succ0$, $c>0$이면 고유벡터가 타원의 주축 방향이며 반축 길이는 $\sqrt{c/\lambda_i}$이다. 단위구 제약 아래 목적함수의 최대 고윳값 방향이 고정된 등위곡선에서 가장 짧은 반축과 대응한다는 점을 구별한다.

---

## 연습문제

1. 일반 행렬 $X$에 대해 $d(X^{-1})$와 $d\log\det X$의 정의역 및 유도 과정을 설명하라.
2. $d\operatorname{vec}(X^TX)$의 Jacobian을 구하고 각 행렬의 크기를 검증하라.

### 기존 연습문제 1

1. 다음 물음에 답하라.  
   (1) 세 점 $(0,-1),(1,2),(-1,0)$을 지나는 이차함수를 구하라.  
   (2) 네 점 $(-1,-2),(0,-4),(1,0),(2,16)$을 지나는 삼차함수를 구하라.  

2. 최소제곱법을 이용하여 답하라.  
   (1) 세 점 $(0,0),(2,-1),(3,4)$에 근사한 일차함수를 구하라.  
   (2) 네 점 $(1,6),(2,1),(-1,5),(-2,2)$에 근사한 이차함수를 구하라.

3. 제약조건 $x^2+y^2=1$ 하에서 $4x^2+2y^2$의 최댓값과 최솟값을 구하고, 그 때의 $(x,y)$ 값을 각각 구하라.

4. 제약조건 $x^2+y^2+z^2=1$ 하에서 $x^2-3y^2+8z^2$의 최댓값과 최솟값을 구하고, 그 때의 $(x,y,z)$ 값을 각각 구하라.

## 원본 내용 대응

- 본 장의 통합 범위: 기존 노트 01의 행렬함수 미분·Jacobian·Hessian·Newton·vec/vech·역행렬/행렬식 미분, 07의 보간·최소제곱·이차형식 및 최적화. 반복된 정의는 하나로 정리하고 가정·계산·증명·반례·기존 연습문제는 주제에 맞게 재배치하였다.

## 참고문헌

- Petersen & Pedersen, *The Matrix Cookbook* (2012), 미분·역행렬 공식. [DTU](https://www2.imm.dtu.dk/pubdb/pubs/3274-full.html).
