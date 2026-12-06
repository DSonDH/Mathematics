# 4. 내적공간, 직교분해와 정사영

> **공통 표기.** 유한차원 벡터공간, 체 $F=\mathbb R$ 또는 $\mathbb C$를 기본으로 한다. 벡터는 열벡터이며 $A^*=\overline A^T$이다. 실수에서는 $A^*=A^T$이다. 내적은 두 번째 인수에 선형인 $\langle u,v\rangle=u^*v$를 사용한다. $r(A)=\operatorname{rank}A$, $\operatorname{Col}(A)=\operatorname{im}A$로 쓴다.

## 전체 학습 순서

[1. 대수구조와 벡터공간](linear_algebra_01_VectorSpaces.md) · [2. 선형사상과 계수](linear_algebra_02_LinearMapsAndRank.md) · [3. 행렬식과 행렬 연산](linear_algebra_03_DeterminantsAndMatrixOperations.md) · [4. 내적과 정사영](linear_algebra_04_InnerProductsAndProjections.md) · [5. 고윳값과 대각화](linear_algebra_05_EigenvaluesAndSpectralTheory.md) · [6. 양정치성과 행렬분해](linear_algebra_06_DefinitenessAndFactorizations.md) · [7. 행렬미적분과 최적화](linear_algebra_07_MatrixCalculusAndOptimization.md) · [8. 통계학과 데이터 분석](linear_algebra_08_StatisticsAndDataAnalysis.md)

TODO: 개념 추가: 편극 항등식, 유한차원 Riesz 표현정리, 추상 수반사상의 존재성과 유일성

## 4.1. 노름과 내적

**정의.** 노름 $\|\cdot\|:V\to[0,\infty)$은 양의 정부호성, 절대동차성 $\|av\|=|a|\|v\|$, 삼각부등식을 만족한다.

**정의.** 내적은 켤레대칭성 $\langle u,v\rangle=\overline{\langle v,u\rangle}$, 두 번째 인수의 선형성, $\langle v,v\rangle>0$ ($v\ne0$)을 만족하는 함수다. 첫 번째 인수에서는 켤레선형이다. 내적은 노름 $\|v\|=\sqrt{\langle v,v\rangle}$을 유도한다.

**Cauchy–Schwarz 부등식.** $|\langle u,v\rangle|^2\le\|u\|^2\|v\|^2$이며 등호는 $u,v$가 선형종속일 때 성립한다.

**증명.** $u=0$이면 즉시 성립한다. 아니면 $c=\langle u,v\rangle/\|u\|^2$로 놓을 때 $0\le\|v-cu\|^2=\|v\|^2-|\langle u,v\rangle|^2/\|u\|^2$이다. 등호는 $v=cu$일 때 성립한다. $\square$

삼각부등식은 $\|u+v\|^2=\|u\|^2+2\operatorname{Re}\langle u,v\rangle+\|v\|^2\le(\|u\|+\|v\|)^2$에서 얻는다. 모든 노름이 내적에서 유도되는 것은 아니다. 예컨대 $\ell_1$ 노름은 평행사변형 법칙을 만족하지 않는다.

### 내적의 종류 및 규약

실수 내적은 쌍선형이며 대칭이다. 복소 내적에서는 두 인수 모두 선형일 수 없다. 실제로 만약 두 인수에 모두 선형이라면 $\langle iv,iv\rangle=i^2\langle v,v\rangle=-\|v\|^2<0$이 되어 양의 정부호성에 모순이다. 이 노트는 $\langle u,cv\rangle=c\langle u,v\rangle$, $\langle cu,v\rangle=\bar c\langle u,v\rangle$의 규약을 사용한다. 첫 번째 인수를 선형으로 택하는 수학 교재의 표기와 모두 가능하지만 혼용하면 안 된다.

내적은 표준 내적에 한정되지 않는다. $G=G^*\succ0$이면 $\langle u,v\rangle_G=u^*Gv$가 내적이고 $\|u\|_G=\sqrt{u^*Gu}$가 노름이다. 연속함수 공간에서 $\langle f,g\rangle=\int_a^b\bar f(t)g(t)\,dt$도 내적이다. 이때 연속성과 양의 길이를 가진 구간이라는 가정 덕분에 적분이 0이면 영함수다. 행렬공간의 Frobenius 내적은 $\langle A,B\rangle_F=\operatorname{tr}(A^*B)$이다. 이들도 같은 공리를 만족하므로 Cauchy–Schwarz와 삼각부등식이 성립한다.

내적이 주어지면 직교성과 각도를 정의하고, 노름이 주어지면 거리 $d(u,v)=\|u-v\|$를 정의할 수 있다. 역방향은 자동으로 성립하지 않는다. 예를 들어 $\|x\|_1=\sum_i|x_i|$는 노름이지만 $u=e_1,v=e_2$에 대해 $\|u+v\|_1^2+\|u-v\|_1^2=8\ne4=2\|u\|_1^2+2\|v\|_1^2$이므로 내적에서 유도되는 노름이 아니다.

## 4.2. 유클리드 공간과 기하학적 벡터

$\mathbb R^n$의 표준내적은 $u^Tv$, 유클리드 노름은 $\sqrt{\sum_i u_i^2}$이다. $u,v\ne0$이면 $\cos\theta=u^Tv/(\|u\|\|v\|)$로 각도를 정의한다. 3차원 외적은

$$u\times v=(u_2v_3-u_3v_2,\ u_3v_1-u_1v_3,\ u_1v_2-u_2v_1)^T.$$

성분 전개로 두 벡터에 직교하며 $\|u\times v\|^2=\|u\|^2\|v\|^2-(u^Tv)^2$임을 확인할 수 있다. 외적의 크기는 평행사변형 넓이이며 $u^T(v\times w)$의 절댓값은 평행육면체 부피다. 외적은 일반 $n$차원 내적공간의 기본연산은 아니다.

벡터곱은 쌍선형이고 $u\times v=-v\times u$이며 일반적으로 결합법칙을 만족하지 않는다. 두 벡터의 차원에 무관하게 정의되는 쐐기곱 $u\wedge v$는 외대수의 2차 원소이며 텐서곱과도 다르다. 복소공간의 표준내적은 $u^*v=\sum_i\bar u_iv_i$이고, 노름은 $\sqrt{\sum_i|u_i|^2}$이다. 실수 내적의 기하학적 각도 해석을 복소 내적에 그대로 적용하지 않는다.

직선은 $x=p+tv$ ($v\ne0$), 평면은 $x=p+su+tv$ (독립인 $u,v$), 또는 3차원에서 $n^T(x-p)=0$ ($n=u\times v$)으로 표현한다. 원점을 지나지 않는 직선·평면은 부분공간이 아니라 아핀공간이다.

### 위치벡터, 방향벡터와 스칼라 투영

두 점 $A=(a_1,\ldots,a_n)$, $B=(b_1,\ldots,b_n)$에 대한 방향벡터 $\overrightarrow{AB}=B-A$이다. 원점에서 점 $A$로 향하는 벡터는 위치벡터다. 두 벡터의 동일성은 좌표별 동일성을 뜻한다. 벡터의 덧셈은 각 성분을 더하고 스칼라배는 각 성분에 스칼라를 곱한다. $v\ne0$인 경우 단위벡터는 $v/\|v\|$이다. 영벡터는 방향이 없으므로 정규화할 수 없다.

$v\ne0$일 때 $u$를 $v$ 방향으로 투영한 스칼라 길이는 $u^Tv/\|v\|$이다. 투영 벡터는 $(v^Tu/v^Tv)v$이다. 내적 $u^Tv$ 자체는 투영 길이에 $\|v\|$를 곱한 스칼라다. 투영 길이의 부호는 같은 방향인지 반대 방향인지를 나타낸다. 두 비영벡터의 각도는 Cauchy–Schwarz 부등식에 의해 $[-1,1]$에 속하는 코사인 값으로 정의된다.

### 벡터곱과 삼중곱의 계산

$$u\times v=\begin{vmatrix}e_1&e_2&e_3\\u_1&u_2&u_3\\v_1&v_2&v_3\end{vmatrix}.$$

이는 실제 스칼라 행렬식이 아니라 첫 행을 기저벡터로 두고 여인수 방식으로 전개하기 위한 표기다. 성분별 곱으로부터 $u^T(u\times v)=v^T(u\times v)=0$이다. 넓이 공식은 $\|u\times v\|^2=\sum_{i<j}(u_iv_j-u_jv_i)^2=\|u\|^2\|v\|^2-(u^Tv)^2$를 전개하면 확인된다. 이는 평행사변형의 밑변 길이와 높이의 곱의 제곱과 일치한다.

**예제.** $u=(2,3,0)^T,v=(-1,2,-2)^T$이면 $u\times v=(-6,4,7)^T$이므로 넓이는 $\sqrt{36+16+49}=\sqrt{101}$이다. $v$가 $u$의 스칼라배인 경우 모든 $2\times2$ 소행렬식이 0이므로 넓이는 0이다. 벡터곱의 반교환법칙, 쌍선형성은 성분 전개로 검증된다. 결합법칙은 실패한다. 예를 들어 $(e_1\times e_1)\times e_2=0$이나 $e_1\times(e_1\times e_2)=-e_2$다.

쐐기곱은 일반 차원에서도 정의되고 $u\wedge v=\sum_{i<j}(u_iv_j-u_jv_i)e_i\wedge e_j$이다. 이는 벡터가 아니라 외대수의 2차 원소이며, 내적과 방향을 추가 지정한 3차원에서는 벡터곱과 대응한다. 외적 행렬 $uv^T$ 및 텐서곱 $u\otimes v$와 구별한다.

### 직선과 평면의 교점 계산

두 서로 다른 점 $p,q$를 지나는 직선은 $p+t(q-p)$로 나타낸다. 세 비공선 점 $a,b,c$를 지나는 평면은 $a+s(b-a)+t(c-a)$로 나타낼 수 있다. 법선벡터 $n=(b-a)\times(c-a)$를 구하면 $n^T(x-a)=0$이 된다. 직선 $x=p+td$를 대입하면 $n^T(p-a)+tn^Td=0$이다. $n^Td\ne0$이면 교점이 유일하고, $n^Td=0$이면 직선이 평면에 포함되거나 만나지 않는다.

## 4.3. 직교기저와 Gram–Schmidt 정규직교화

직교기저는 서로 다른 기저벡터들의 내적이 0인 기저다. 정규직교기저 (orthonormal basis)는 각 벡터의 노름도 1이다. 단위벡터만으로 이루어진 기저가 반드시 직교하는 것은 아니다.

서로 직교하는 영이 아닌 벡터들은 독립이다. $\sum_j a_jq_j=0$에 $q_i$와 내적을 취하면 $a_i\|q_i\|^2=0$이기 때문이다.

독립인 $v_1,\ldots,v_k$로부터 다음을 정의한다.

$$w_i=v_i-\sum_{j<i}q_j\langle q_j,v_i\rangle,\qquad q_i=\frac{w_i}{\|w_i\|}.$$

**증명.** 귀납적으로 이전 $q_j$들이 정규직교라고 하면 $\langle q_j,w_i\rangle=0$이다. $w_i=0$이라면 $v_i$가 이전 벡터들의 span에 속하여 독립성에 모순이다. 따라서 정규화가 가능하며 각 단계의 span은 보존된다. $\square$

정규직교기저에서는 $v=\sum_i q_i\langle q_i,v\rangle$이며 $\|v\|^2=\sum_i|\langle q_i,v\rangle|^2$이다 (Parseval 항등식).

### 정규직교 집합, 좌표와 정규직교행렬

직교 집합의 벡터들은 영벡터를 제외하고 독립이며, 기저인지 여부는 생성 조건까지 확인해야 한다. 예를 들어 $(1,0,0)^T,(0,1,0)^T$는 $\mathbb R^3$에서 정규직교 집합이지만 전체 공간의 기저는 아니다. 단위벡터 기저의 예로 $(1,0)^T,(1,1)^T/\sqrt2$가 있으며 직교 기저이나 정규화되지 않은 예는 $(2,0)^T,(0,3)^T$이다.

직사각행렬 $Q\in F^{m\times n}$에서 $Q^*Q=I_n$은 열들이 정규직교임을 뜻한다. 반대로 $QQ^*=I_m$은 행들이 정규직교임을 뜻한다. 전자는 $n\le m$, 후자는 $m\le n$일 때만 가능하다. 정사각에서는 어느 한쪽이 성립하면 다른 쪽도 성립하고 $Q^{-1}=Q^*$이다. 예를 들어 $Q=(1,0)^T$이면 $Q^*Q=1$이나 $QQ^*=\operatorname{diag}(1,0)$이다.

**Gram–Schmidt의 기하학.** 각 단계에서 이전 정규직교벡터 $q_j$ 방향의 좌표 $\langle q_j,v_i\rangle$를 구해 그 성분을 제거한다. 이후 $w_i$를 단위벡터로 만든다. 제거 과정은 직교성을 만들고 정규화 과정은 노름을 1로 만든다. 이미 독립인 벡터에서 실행하면 한 번도 영벡터가 발생하지 않는다. 입력이 종속이면 특정 단계에서 $w_i=0$이므로 그 단계의 벡터를 제외하여 독립 부분을 추출한다.

이 과정에서 $v_i=\sum_{j\le i}r_{ji}q_j$, $r_{ji}=\langle q_j,v_i\rangle$, $r_{ii}=\|w_i\|$이다. 즉 $A=[v_1\cdots v_n]=QR$이며 $R$은 상삼각행렬이다. 대각 원소는 양수다. 따라서 이 방법은 정규직교기저 구성뿐 아니라 QR 분해, 최소제곱 계산, 중복 고윳값의 고유공간 내부 직교화에 직접 연결된다.

### 세 종류의 직교변환

**Helmert 행렬.** 첫 행은 $\mathbf1_n^T/\sqrt n$이고, $k+1$번째 행 ($k=1,\ldots,n-1$)은 첫 $k$개 성분이 1, 다음 성분이 $-k$, 나머지가 0인 벡터를 $\sqrt{k(k+1)}$로 나눈 것이다. 예를 들어

$$H_3=\begin{pmatrix}1/\sqrt3&1/\sqrt3&1/\sqrt3\\1/\sqrt2&-1/\sqrt2&0\\1/\sqrt6&1/\sqrt6&-2/\sqrt6\end{pmatrix}.$$

각 대비행의 성분 합은 0이므로 첫 행과 직교한다. 두 대비행에서 더 긴 행은 짧은 행의 비영 성분 위치에서 동일한 값이므로 내적은 0이고, 각 행의 제곱합은 1이다. 따라서 $HH^T=I$이다. 평균과 대비를 분리하는 직교변환으로 사용된다.

**Givens 회전.** $I_n$의 $(i,j)$ 평면 블록만 $\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}$로 바꾼 행렬이다. 블록의 전치와 곱이 항등이므로 전체 행렬도 직교다. 두 성분 $(a,b)^T$에서 $r=\sqrt{a^2+b^2}>0$, $c=a/r$, $s=-b/r$를 택하면 $(ca-sb,sa+cb)^T=(r,0)^T$가 된다. 이 원리로 QR에서 특정 성분을 제거한다.

**Householder 반사.** $v^*v=1$이면 $H=I-2vv^*$, $H^*=H$이고 $H^2=I-4vv^*+4v(v^*v)v^*=I$이다. $Hv=-v$이고 $w\perp v$이면 $Hw=w$이다. 실수 $x\ne0$에 대해 $u=x-\alpha e_1$, $\alpha=\pm\|x\|$이고 $u\ne0$일 때 $v=u/\|u\|$로 선택하면 $Hx=\alpha e_1$이다. 실제 계산에서는 상쇄를 피하기 위해 부호를 선택한다. 이로써 한 번에 한 열 아래 여러 성분을 제거할 수 있다.

### 원본 Gram–Schmidt 예제의 단계별 계산

$v_1=(1,0,1)^T$, $v_2=(1,1,0)^T$, $v_3=(0,1,1)^T$를 정규직교화한다.

**1단계.** $w_1=v_1$, $\|w_1\|=\sqrt2$이므로 $q_1=(1,0,1)^T/\sqrt2$이다.

**2단계.** $q_1^Tv_2=1/\sqrt2$이므로

$$w_2=v_2-q_1(q_1^Tv_2)=(1,1,0)^T-\tfrac12(1,0,1)^T=(1/2,1,-1/2)^T.$$

$\|w_2\|^2=3/2$인 까닭에 $q_2=(1,2,-1)^T/\sqrt6$이다. $q_1^Tq_2=(1-1)/\sqrt{12}=0$이다.

**3단계.** $q_1^Tv_3=1/\sqrt2$, $q_2^Tv_3=1/\sqrt6$이므로

$$\begin{aligned}w_3&=v_3-q_1(q_1^Tv_3)-q_2(q_2^Tv_3)\\&=(0,1,1)^T-\tfrac12(1,0,1)^T-\tfrac16(1,2,-1)^T\\&=(-2/3,2/3,2/3)^T.\end{aligned}$$

$\|w_3\|=2/\sqrt3$이므로 $q_3=(-1,1,1)^T/\sqrt3$이다. 직접 내적을 계산하면 $q_1^Tq_3=q_2^Tq_3=0$이고 각 벡터의 노름이 1이다. 원래 세 벡터는 독립이고 따라서 $q_1,q_2,q_3$는 전체 공간의 정규직교기저다. $A=[v_1\ v_2\ v_3]$에 대응하는 $R$은

$$R=\begin{pmatrix}\sqrt2&1/\sqrt2&1/\sqrt2\\0&\sqrt{3/2}&1/\sqrt6\\0&0&2/\sqrt3\end{pmatrix}.$$

위 행렬의 대각성분은 각각 $\|w_i\|$이고 위삼각 성분은 사영 좌표다. $Q=[q_1\ q_2\ q_3]$에 대해 $QR=A$가 성립한다.

## 4.4. 직교여공간과 직교분해

$W^\perp=\{v:\langle w,v\rangle=0,\ \forall w\in W\}$라 한다. 유한차원 내적공간에서 $V=W\oplus W^\perp$이고 $\dim W^\perp=\dim V-\dim W$이다.

**증명.** $W$의 정규직교기저 $(q_1,\ldots,q_k)$를 전체 공간의 정규직교기저로 확장한다. 나머지 벡터들의 span이 정확히 $W^\perp$다. 모든 벡터를 이 기저로 전개하면 직교분해와 차원 공식이 나온다. $\square$

### 직교여공간의 성질 및 직교직합

$W^\perp$는 부분공간이다. $u,v$가 모든 $w\in W$에 직교하면 $\langle w,au+bv\rangle=0$이다. $x\in W\cap W^\perp$이면 자기 자신과 직교하여 $\|x\|^2=0$이므로 $x=0$이다. 따라서 $W\oplus W^\perp$라는 표기가 정당하다. $W\subseteq(W^\perp)^\perp$이고 유한차원에서 두 공간의 차원이 같으므로 $(W^\perp)^\perp=W$이다. 일반 무한차원 내적공간에서는 추가 닫힘 조건이 필요하다.

여러 부분공간이 쌍별 직교하면 $\sum_i w_i=0$에서 $0=\|\sum_iw_i\|^2=\sum_i\|w_i\|^2$이므로 모든 성분이 0이다. 따라서 직교직합이면 자동으로 직합이지만 역은 성립하지 않는다 (1.5절). 이때 모든 $x=\sum_iw_i$의 노름 제곱은 각 성분의 제곱합이다.

## 4.5. 사영과 정사영
FIXME: 사영의 정의에서 선형성 조건 누락

**정의.** $P:V\to V$가 $P^2=P$를 만족하면 사영 (projection)이다. $x=Px+(I-P)x$에서 첫 항은 $\operatorname{im}P$, 둘째 항은 $\ker P$이고, 두 공간의 교집합은 영공간이다. 따라서 $V=\operatorname{im}P\oplus\ker P$이다.

정사영 (orthogonal projection)은 두 공간이 직교하는 경우다. 일반 사영은 정사영일 필요가 없다. 예컨대 $P=\begin{pmatrix}1&1\\0&0\end{pmatrix}$는 멱등이지만 대칭이 아니다.

**정리.** 유한차원 내적공간에서 $W$로의 정사영은 유일하며 $Q$가 $W$의 정규직교기저를 열로 가지면 $P_W=QQ^*$이다.

**증명.** $Q^*Q=I$이므로 $Px\in W$이고 $Q^*(x-Px)=0$이다. 따라서 $x-Px\in W^\perp$이다. 직교분해의 직접합 성질로 유일하다. $\square$

**최소거리 정리.** 모든 $w\in W$에 대해

$$\|x-w\|^2=\|x-P_Wx\|^2+\|P_Wx-w\|^2.$$

이는 두 항의 직교성으로부터 성립한다. 따라서 $P_Wx$는 $W$에서 $x$에 가장 가까운 유일한 벡터다.

**정리.** $P$가 정사영일 필요충분조건은 $P^2=P$와 $P^*=P$이다.

**증명.** 정사영은 $QQ^*$ 꼴이므로 두 조건을 만족한다. 반대로 $u=Px$, $v\in\ker P$이면 $\langle u,v\rangle=x^*P^*v=0$이다. 위의 일반 사영 직합이 직교직합이므로 정사영이다. $\square$

### 멱등행렬 및 여사영의 완전한 성질

$P^2=P$이면 $Px=x$인 벡터들의 집합이 정확히 $\operatorname{im}P$이다. $Px\in\operatorname{im}P$이고 $P(Px)=Px$이므로 한 방향은 즉시 성립하며, $Px=x$이면 $x$가 상에 속한다. 또한 $(I-P)^2=I-P$, $P(I-P)=(I-P)P=0$이다. $\operatorname{im}(I-P)=\ker P$이고 $\ker(I-P)=\operatorname{im}P$이다. 따라서 차원정리로 $r(I-P)=n-r(P)$이다. 이 공식에는 대칭성이 필요하지 않다.

모든 양의 정수 $k$에 대해 $P^k=P$이며, $P-I$는 일반적으로 멱등이 아니다. 서로 교환하는 두 멱등행렬 $P,Q$의 곱은 $(PQ)^2=P^2Q^2=PQ$이므로 멱등이다. 둘 다 정사영이고 교환하면 $PQ$도 정사영이며 상은 $\operatorname{im}P\cap\operatorname{im}Q$이다. 왜냐하면 $PQx$는 두 상에 모두 속하고 두 상의 교집합 원소 $w$에 대해서는 $PQw=w$이기 때문이다. 교환하지 않는 경우에는 일반적으로 이 결론이 성립하지 않는다.

멱영행렬 (nilpotent)은 어떤 양의 정수 $k$에 대해 $A^k=0$인 행렬이다. $A^2=0$은 그 특수한 경우다. $A^2=I$는 대합행렬 (involution)이고, 멱항행렬 (unipotent)은 $A-I$가 멱영인 행렬이다. 이 개념들은 멱등성과 서로 다르다.

정사영의 경우 $P^*=P$도 성립한다. 따라서 $M=I-P$도 정사영이며 $x=Px+Mx$는 직교분해이다. 교차항 $\langle Px,Mx\rangle=x^*P(I-P)x=0$이므로 $\|x\|^2=\|Px\|^2+\|Mx\|^2$이다. 특히 $\|Px\|\le\|x\|$이다. 또한 $\|Px\|^2=x^*P^*Px=x^*Px\ge0$이므로 정사영은 PSD이다. $P$와 $I-P$가 각각 PSD라는 점은 $0\preceq P\preceq I$라고 표현할 수 있다.

### 정사영의 수치 예제

$W=\operatorname{span}(1,2)^T$이면 단위벡터 $q=(1,2)^T/\sqrt5$를 사용해 $P_W=qq^T=\frac15\begin{pmatrix}1&2\\2&4\end{pmatrix}$이다. $x=(3,1)^T$를 사영하면 $Px=(1,2)^T$이고 잔차 $(2,-1)^T$는 $W$에 직교한다. $\|x\|^2=10=5+5$이다. 일반적인 사영 $P=\begin{pmatrix}1&1\\0&0\end{pmatrix}$는 동일한 상 $x$축을 갖지만 핵이 $\operatorname{span}(-1,1)^T$여서 수직으로 사영하지 않는다.

## 4.6. 열공간에 대한 정사영과 최소제곱

$X\in F^{n\times p}$, $y\in F^n$이라 하자. $X\beta$가 $y$의 열공간 정사영일 필요충분조건은 $y-X\beta\perp\operatorname{im}X$이다. 네 기본 부분공간 관계를 이용하면

$$X^*X\beta=X^*y.$$

이를 정규방정식 (normal equation)이라 한다. 모든 $X,y$에 대해 해가 존재한다. 실제로 $\ker(X^*X)=\ker X$이고 $X^*X$가 자기수반이므로 $\operatorname{im}(X^*X)=(\ker X)^\perp=\operatorname{im}X^*$이다. 따라서 $X^*y$는 정규방정식의 계수행렬의 상에 속한다.

$r(X)=p$이면 $X^*X$가 가역이므로

$$\hat\beta=(X^*X)^{-1}X^*y,\qquad P_X=X(X^*X)^{-1}X^*.$$

계수가 부족하면 계수벡터는 유일하지 않지만 적합벡터 $X\hat\beta$는 유일하다. 일반해는 6장의 Moore–Penrose 역행렬을 이용한다.

### 최대 열계수 정사영 공식의 직접 검증

$X\in F^{n\times p}$, $r(X)=p$라 하자. $G=X^*X$는 자기수반 가역이다. $P=XG^{-1}X^*$라 하면

$$P^2=XG^{-1}X^*XG^{-1}X^*=XG^{-1}GG^{-1}X^*=P,\qquad P^*=X(G^{-1})^*X^*=P.$$

여기서 $X^*$ 자체가 대칭이라는 가정을 하지 않는다. $G$와 $G^{-1}$이 자기수반인 것을 사용한다. 또한 $Py=X(G^{-1}X^*y)\in\operatorname{Col}(X)$이므로 $\operatorname{im}P\subseteq\operatorname{im}X$이다. 반대로 $y=X\beta$라면 $Py=XG^{-1}G\beta=y$이므로 $\operatorname{im}X\subseteq\operatorname{im}P$이다. 두 포함관계에서 상이 일치한다. 따라서 $P$는 정확히 $X$의 열공간으로의 정사영이다. $\ker P=\ker X^*$, $r(P)=p$, $\operatorname{tr}P=p$이다. 잔차는 $X^*(I-P)y=0$을 만족한다.

### 최대 열계수가 아닌 경우의 일반화역행렬

계수 $r<p$인 경우 $X^*X$의 통상 역은 존재하지 않는다. 열을 순열로 재배열하여 $X=[X_1\ X_2]$이고 $X_1$의 열 $r$개가 독립이며 $X_2=X_1C$라고 하자. $G_1=X_1^*X_1$로 두면

$$X^*X=\begin{pmatrix}G_1&G_1C\\C^*G_1&C^*G_1C\end{pmatrix},\qquad H=\begin{pmatrix}G_1^{-1}&0\\0&0\end{pmatrix}.$$

직접 대입하면 $(X^*X)H(X^*X)=X^*X$이므로 $H$는 Gram 행렬의 일반화역행렬이다. 이때 $XHX^*=X_1G_1^{-1}X_1^*$는 $X_1$과 $X$의 공통 열공간 정사영이다. 원래 열 순서로 돌아갈 때에는 순열행렬로 $H$의 좌표를 되돌려야 한다. $X=0$인 경우에는 사영도 영행렬이다.

실제로 임의의 일반화역행렬 $G$ ($X^*XG X^*X=X^*X$)를 선택해도 $XGX^*$는 동일한 정사영이다. $K=X^*X$로 놓으면 $\operatorname{im}K=\operatorname{im}X^*$이므로 모든 $y$에 대해 $X^*y=Kt$인 $t$가 존재한다. $K G K=K$이므로 $K(GKt-t)=0$이다. $\ker K=\ker X$에서 $X G Kt=Xt$를 얻는다. 따라서 $XGX^*y=Xt$이고 $X^*(y-Xt)=0$이다. 이는 정사영의 두 조건을 만족하므로 $G$의 선택과 무관하게 유일하다. 특히 $X(X^*X)^+X^*=XX^+$이다 (6.5절).

### 정규방정식의 가해성: 계수에 의한 별도 증명

$$r(X^*)=r(X^*X)\le r([X^*X\mid X^*y])=r(X^*[X\mid y])\le r(X^*).$$

양 끝이 같으므로 첨가행렬과 계수행렬의 계수가 같다. 2장의 가해 조건으로 $X^*X\beta=X^*y$는 항상 해를 가진다. 또한 $\beta_0$가 해이면

$$\|y-X\beta\|^2=\|y-X\beta_0\|^2+\|X(\beta-\beta_0)\|^2$$

이다. 가운데 교차항은 $X^*(y-X\beta_0)=0$ 때문에 0이다. 따라서 정규방정식의 해는 최소제곱해이고 필요한 조건이기도 하다. 최소화하는 계수가 유일한 조건은 $\ker X=\{0\}$이다.

## 4.7. 중첩된 부분공간의 정사영

**정리.** $U\subseteq W$이면 $P_WP_U=P_UP_W=P_U$이고 $P_W-P_U$는 $W\cap U^\perp$로의 정사영이다.

**증명.** $P_Ux\in W$이므로 $P_WP_U=P_U$이다. 수반을 취하면 반대 곱도 같다. 차이의 제곱은 $P_W-2P_U+P_U=P_W-P_U$이고 자기수반이다. 그 상의 원소는 $W$에 속하고 $P_U$에 의해 0으로 사상된다. 반대로 $z\in W\cap U^\perp$이면 $(P_W-P_U)z=z$이다. $\square$

임의의 두 정사영의 합이 정사영이 되는 조건은 두 상공간의 직교성이다. 충분성은 교차곱이 0인 것으로 확인한다. 필요성은 $(P+Q)^2=P+Q$부터 $PQ+QP=0$이고, 양쪽에 $P$를 곱해 $2PQP=0$, $\|QPx\|^2=x^*PQP x=0$을 얻으면 된다.

### 분할 정사영: 열공간, Schur 보완과 순차적 분해

$X=[X_0\ X_1]$이고 $P_0$를 $\operatorname{im}X_0$의 정사영으로 둔다. $X_{1\mid0}=(I-P_0)X_1$이면 다음이 성립한다.

$$\operatorname{Col}([X_0\ X_1])=\operatorname{Col}([X_0\ X_{1\mid0}])=\operatorname{Col}(X_0)\oplus_\perp\operatorname{Col}(X_{1\mid0}).$$

**증명.** 첫 번째 공간의 임의의 원소는 $X_0a+X_1b=X_0a+P_0X_1b+(I-P_0)X_1b$이다. 앞 두 항은 $\operatorname{im}X_0$에, 마지막은 $\operatorname{im}X_{1\mid0}$에 속한다. 역으로 $X_0a+X_{1\mid0}b=X_0a+X_1b-P_0X_1b$이므로 원 공간에 속한다. $X_0^*X_{1\mid0}=X_0^*(I-P_0)X_1=0$이므로 두 공간은 직교하고 그 합은 직합이다. 따라서 $P_X=P_0+P_{1\mid0}$, $P_0P_{1\mid0}=0$이며 $r(X)=r(X_0)+r(X_{1\mid0})$이다. $\square$

**블록 역행렬을 이용한 별도 증명.** 전체 $X$가 최대 열계수라 하자. $G=X_0^*X_0$, $H=X_0^*X_1$, $J=X_1^*X_1$로 두면 $X^*X=\begin{pmatrix}G&H\\H^*&J\end{pmatrix}$이고 Schur 보완은

$$S=J-H^*G^{-1}H=X_1^*(I-P_0)X_1=X_{1\mid0}^*X_{1\mid0}.$$

3장의 블록 역행렬 공식에 의해

$$ (X^*X)^{-1}=\begin{pmatrix}G^{-1}+G^{-1}HS^{-1}H^*G^{-1}&-G^{-1}HS^{-1}\\-S^{-1}H^*G^{-1}&S^{-1}\end{pmatrix}.$$

이를 $P_X=X(X^*X)^{-1}X^*$에 대입하고 네 블록을 전개하면

$$\begin{aligned}P_X&=X_0G^{-1}X_0^*+X_0G^{-1}HS^{-1}H^*G^{-1}X_0^*\\&\quad-X_0G^{-1}HS^{-1}X_1^*-X_1S^{-1}H^*G^{-1}X_0^*+X_1S^{-1}X_1^*\\&=P_0+(X_1-X_0G^{-1}H)S^{-1}(X_1-X_0G^{-1}H)^*\\&=P_0+X_{1\mid0}S^{-1}X_{1\mid0}^*=P_0+P_{1\mid0}.\end{aligned}$$

계수가 부족하더라도 첫 번째 부분공간 증명은 여전히 성립한다. 블록 통상역 대신 일반화역을 무조건 대입하면 안 된다. 이 결과는 8.3절의 FWL 및 순차적 분산 분해로 이어진다.

### 대칭 멱등행렬의 합에 관한 동치조건

같은 크기의 자기수반행렬 $A,B$에 대해 다음은 동치다.

1. $A^2=A, B^2=B, AB=0$이다.
2. $(A+B)^2=A+B$, $r(A+B)=r(A)+r(B)$이다.
3. $(A+B)^2=A+B$, $A^2=A$, $B\succeq0$이다.

**(1)⇒(2).** 자기수반에 의해 $BA=0$이고 제곱을 전개하면 $(A+B)^2=A+B$이다. 두 상은 직교하므로 $\operatorname{im}(A+B)=\operatorname{im}A\oplus_\perp\operatorname{im}B$이고 계수가 더해진다.

**(2)⇒(1).** $P=A+B$라 하자. $\operatorname{im}P\subseteq\operatorname{im}A+\operatorname{im}B$이다. 계수 등식과 차원 합 공식 때문에 $\operatorname{im}P=\operatorname{im}A\oplus\operatorname{im}B$이며 교집합은 0이다. 이 단계에서 두 공간이 직교한다고 바로 결론 내려서는 안 된다. $x\in\operatorname{im}A$이면 $Px=x$이다. $Ax+Bx=x$에서 $Ax-x\in\operatorname{im}A$, $Bx\in\operatorname{im}B$이므로 $Ax=x,Bx=0$이다. 따라서 $A^2=A, BA=0$이다. 같은 논리로 $B^2=B, AB=0$이다. 자기수반 멱등이므로 상들은 직교하고 $B\succeq0$이다. (3)도 따른다.

**(3)⇒(1).** $P=A+B$라 하면 $P,A$는 정사영이고 $P-A=B\succeq0$이다. $x\in\ker P$이면 $0\le x^*Bx=x^*(P-A)x=-\|Ax\|^2\le0$이므로 $Ax=0$이다. 따라서 $\ker P\subseteq\ker A$이고 직교여공간을 취하면 $\operatorname{im}A\subseteq\operatorname{im}P$이다. 중첩 부분공간의 정사영 정리에 의해 $B=P-A$도 정사영이고 $AB=0$이다. $\square$ 이 증명은 대칭성만으로 $AB=BA$를 가정하는 오류를 피한다.

---

## 연습문제

1. 멱등행렬 $P$가 정사영이 아닐 수 있음을 예시하고 $\operatorname{tr}P=r(P)$는 성립함을 증명하라.
2. $P_U+P_W$가 정사영이 될 필요충분조건을 증명하라.
3. 정규방정식이 항상 해를 갖는다는 사실을 계수부등식만을 이용하여 다시 증명하라.

### 기존 연습문제 1

1. 다음 두 벡터 $\mathbf{u}, \mathbf{v}$의 사잇각 $\theta$에 대하여 $\cos\theta$를 구하라.  
   (1) $\mathbf{u}=(-3,5), \mathbf{v}=(2,7)$  
   (2) $\mathbf{u}=(2,1,3), \mathbf{v}=(1,2,-4)$  
   (3) $\mathbf{u}=(2,0,1,-2), \mathbf{v}=(1,5,-3,2)$  

2. 다음 두 벡터 $\mathbf{u}, \mathbf{v}$에 의해 결정되는 평행사변형의 넓이를 구하라.  
   (1) $\mathbf{u}=(2,3,0), \mathbf{v}=(-1,2,-2)$  
   (2) $\mathbf{u}=(-3,1,-3), \mathbf{v}=(6,-2,6)$  

3. 점 $(-1,-1,0), (2,0,1)$을 지나는 직선이 세 점 $(1, -1, 0), (1, 2, 0), (0, 0, 2)$를 지나는 평면과 만나는 교점의 좌표를 구하라.

4. 두 벡터 $\mathbf{a}=(2,0), \mathbf{b}=(1,3)$으로 구성된 행렬의 $\det([a\ b])$의 기하학적 의미를 설명하라.

5. 세 벡터 $\mathbf{a}=(2,0,0), \mathbf{b}=(0,3,0), \mathbf{c}=(1,1,1)$로 구성된 행렬
   $$
   \det
   \begin{pmatrix}
   2 & 0 & 1\\
   0 & 3 & 1\\
   0 & 0 & 1
   \end{pmatrix}
   $$
   의 값을 구하고 평행육면체의 부피와의 관계를 설명하라.

### 기존 연습문제 2

1. 세 벡터
$u = (1 - i,\ 4 + 2i,\ 3)$,
    $v = (2,\ 3i,\ 4-i)$,
    $w = (2 + i,\ -2i,\ 4 - 5i)$
    에 대하여 $\overline{\langle u, w \rangle + \langle \|u\| v, u \rangle}$
    을 계산하라.

## 원본 내용 대응

- 본 장의 통합 범위: 기존 노트 01의 직교행렬·Gram–Schmidt·멱등·정사영·분할 정사영, 02의 기하학적 벡터, 03 및 06의 노름·내적·직교기저, 04의 정규방정식. 반복된 정의는 하나로 정리하고 가정·계산·증명·반례·기존 연습문제는 주제에 맞게 재배치하였다.

## 참고문헌

- Axler, *Linear Algebra Done Right*, 4판, 6장; Strang, MIT 18.06, [Projection matrices and least squares](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-16-projection-matrices-and-least-squares/).
