# 5. 고윳값과 스펙트럼 이론

> **공통 표기.** 유한차원 벡터공간, 체 $F=\mathbb R$ 또는 $\mathbb C$를 기본으로 한다. 벡터는 열벡터이며 $A^*=\overline A^T$이다. 실수에서는 $A^*=A^T$이다. 내적은 두 번째 인수에 선형인 $\langle u,v\rangle=u^*v$를 사용한다. $r(A)=\operatorname{rank}A$, $\operatorname{Col}(A)=\operatorname{im}A$로 쓴다.

## 전체 학습 순서

[1. 대수구조와 벡터공간](linear_algebra_01_VectorSpaces.md) · [2. 선형사상과 계수](linear_algebra_02_LinearMapsAndRank.md) · [3. 행렬식과 행렬 연산](linear_algebra_03_DeterminantsAndMatrixOperations.md) · [4. 내적과 정사영](linear_algebra_04_InnerProductsAndProjections.md) · [5. 고윳값과 대각화](linear_algebra_05_EigenvaluesAndSpectralTheory.md) · [6. 양정치성과 행렬분해](linear_algebra_06_DefinitenessAndFactorizations.md) · [7. 행렬미적분과 최적화](linear_algebra_07_MatrixCalculusAndOptimization.md) · [8. 통계학과 데이터 분석](linear_algebra_08_StatisticsAndDataAnalysis.md)

TODO: 개념 추가: 불변부분공간과 제한사상, 다항식 환과 Bézout 항등식

## 5.0. 복소벡터공간과 복소내적공간 (Complex vector and inner product spaces)

실수 행렬만 다루더라도 특성다항식의 근이 복소수일 수 있다. 또한 실수 행렬의 직교 대각화보다 더 일반적인 유니터리 대각화를 이해하기 위해서는 복소수체 위의 벡터공간, 복소켤레, 복소내적 및 켤레전치의 개념을 먼저 정의해야 한다.

### 5.0.1. 복소벡터공간의 정의

**정의.** 복소수체 $\mathbb C$ 위의 벡터공간을 복소벡터공간 (complex vector space)이라 한다. 집합 $V$에 덧셈 $V\times V\to V$과 스칼라배 $\mathbb C\times V\to V$가 정의되어 있고, 벡터공간 공리를 만족한다. 즉 $(V,+)$는 아벨군이며, 모든 $a,b\in\mathbb C$, $u,v\in V$에 대해

$$a(bv)=(ab)v,\quad 1v=v,\quad a(u+v)=au+av,\quad (a+b)v=av+bv$$

가 성립한다. 복소수체 위의 가군이라는 표현과 동치다.

**예제.** 모든 복소 $n$-튜플의 집합

$$\mathbb C^n=\{(z_1,\ldots,z_n)^T:z_j\in\mathbb C\}$$

은 성분별 연산 아래 복소벡터공간을 이룬다. 복소수체 기준으로 차원은 $n$이다. 스칼라를 실수로 제한하면 같은 집합을 실수벡터공간으로 간주할 수 있으며 차원은 $2n$이다. 실제로 복소기저 $e_1,\ldots,e_n$에서 실수기저 $e_1,\ldots,e_n,ie_1,\ldots,ie_n$을 얻는다. 따라서 차원은 반드시 어떤 체에 대한 차원인지 명시해야 한다.

### 5.0.2. 실수부, 허수부와 복소켤레

벡터 $v\in\mathbb C^n$의 각 성분을 $v_j=a_j+ib_j$ ($a_j,b_j\in\mathbb R$)로 표현하자. 그러면

$$v=(a_1+ib_1,\ldots,a_n+ib_n)^T=a+ib,$$

$$\operatorname{Re}(v)=a=(a_1,\ldots,a_n)^T,\qquad \operatorname{Im}(v)=b=(b_1,\ldots,b_n)^T.$$

**정의.** 벡터의 복소켤레 (complex conjugate)는 각 성분의 켤레를 취한 벡터다.

$$\bar v=(\overline{v_1},\ldots,\overline{v_n})^T=a-ib.$$

행렬 $A=(a_{ij})\in\mathbb C^{m\times n}$에 대해서도 성분별로 $\bar A=(\overline{a_{ij}})$를 정의한다. 켤레는 행과 열의 위치를 바꾸지 않는다.

| 구분 | 성질 | 가정 |
|---|---|---|
| 이중 켤레 | $\overline{\bar v}=v$, $\overline{\bar A}=A$ | 일반 복소벡터·행렬 |
| 실수 성분 판정 | $\bar v=v$, $\bar A=A$ | 각각 실수벡터·실수행렬과 동치 |
| 덧셈과 뺄셈 | $\overline{u\pm v}=\bar u\pm\bar v$ | 같은 크기 |
| 스칼라배 | $\overline{cv}=\bar c\bar v$, $\overline{cA}=\bar c\bar A$ | $c\in\mathbb C$ |
| 행렬의 합과 차 | $\overline{A\pm B}=\bar A\pm\bar B$ | 같은 크기 |
| 행렬곱 | $\overline{AB}=\bar A\bar B$ | 크기가 호환됨 |
| 전치와 켤레 | $\overline{A^T}=(\bar A)^T$ | 일반 복소행렬 |

**증명.** 벡터와 행렬의 합, 차, 스칼라배는 성분별로 계산되므로 복소수의 켤레 연산법칙을 적용하면 된다. 행렬곱은 $\overline{(AB)_{ij}}=\overline{\sum_k a_{ik}b_{kj}}=\sum_k\bar a_{ik}\bar b_{kj}=(\bar A\bar B)_{ij}$이다. 따라서 켤레만 취할 때에는 곱의 순서가 바뀌지 않는다. $\square$

**주의.** 켤레사상 $v\mapsto\bar v$는 실수에 대해서는 선형이지만 복소수에 대해서는 켤레선형 (conjugate-linear)이다. 예를 들어 $\overline{iv}=-i\bar v$이므로 일반적으로 $\overline{iv}\ne i\bar v$이다.

### 5.0.3. 복소내적 (Complex inner product)

**정의.** 복소벡터공간 $V$의 내적은 $\langle\cdot,\cdot\rangle:V\times V\to\mathbb C$인 함수로 다음 조건을 만족한다. 이 노트의 규약은 **두 번째 인수에 대해 선형**이다.

1. 켤레대칭성: $\langle u,v\rangle=\overline{\langle v,u\rangle}$.
2. 두 번째 인수의 선형성: $\langle u,av+bw\rangle=a\langle u,v\rangle+b\langle u,w\rangle$.
3. 양의 정부호성: $\langle v,v\rangle\ge0$, 그리고 $\langle v,v\rangle=0\iff v=0$이다.

첫 번째 인수의 켤레선형성은 첫 두 조건에서 유도된다.

$$\begin{aligned}\langle au+bv,w\rangle&=\overline{\langle w,au+bv\rangle}\\&=\overline{a\langle w,u\rangle+b\langle w,v\rangle}\\&=\bar a\langle u,w\rangle+\bar b\langle v,w\rangle.\end{aligned}$$

복소 내적을 두 인수 모두에 대해 선형으로 정의하면 $\langle iv,iv\rangle=i^2\langle v,v\rangle=-\langle v,v\rangle$가 되어 양의 정부호성과 모순이다. 따라서 하나의 인수에는 반드시 켤레선형성을 사용한다.

**표준 복소내적.** $u,v\in\mathbb C^n$에서

$$\boxed{\langle u,v\rangle=u^*v=\sum_{j=1}^n\overline{u_j}v_j}.$$

이는 켤레대칭성 및 선형성을 만족하며 $\langle v,v\rangle=\sum_j|v_j|^2\ge0$이고 영일 필요충분조건은 모든 $v_j=0$인 것이다. 따라서 내적의 세 공리를 만족한다. 내적에서 유도되는 노름은

$$\|v\|=\sqrt{v^*v}=\sqrt{\sum_{j=1}^n|v_j|^2}$$

이며 거리 $d(u,v)=\|u-v\|$, 직교성 $u\perp v\iff u^*v=0$을 정의할 수 있다.

06 원본에서는 첫 번째 인수에 대해 선형인 규약 $\langle u,v\rangle_{\rm alt}=\sum_j u_j\overline{v_j}$을 사용하였다. 이 규약도 유효하나 $\langle u,v\rangle_{\rm alt}=\overline{\langle u,v\rangle}$이므로 05 원본의 표준 규약과 혼용해서는 안 된다. 이 통합본에서는 전체 증명과 연습문제에 05의 규약을 적용한다.

**Cauchy–Schwarz 부등식.** $u\ne0$이면 $c=\langle u,v\rangle/\|u\|^2$에 대해

$$0\le\|v-cu\|^2=\|v\|^2-\frac{|\langle u,v\rangle|^2}{\|u\|^2}.$$

따라서 $|\langle u,v\rangle|\le\|u\|\|v\|$이다. $u=0$일 때도 자명하며 등호는 두 벡터가 선형종속일 때 성립한다. Gram–Schmidt에서 정사영 성분은 $q\langle q,v\rangle$이다. 이 내적 규약은 복소 고유공간에서 정규직교기저를 구성할 때에도 동일하게 적용한다.

**계산 예제.** $u=(1+i,2)^T$, $v=(i,1-i)^T$이면

$$\langle u,v\rangle=(1-i)i+2(1-i)=3-i,\quad\langle v,u\rangle=3+i.$$

또한 $\|u\|=\sqrt6$, $\|v\|=\sqrt3$이다. 복소내적은 일반적으로 복소수지만 자신의 노름 제곱에 해당하는 내적은 음이 아닌 실수다.

### 5.0.4. 켤레전치와 수반사상 (Conjugate transpose and adjoint)

**정의.** $A=(a_{ij})\in\mathbb C^{m\times n}$의 켤레전치 또는 에르미트 전치 (conjugate transpose, Hermitian transpose)는 다음과 같다.

$$A^*=\overline{A^T}=(\bar A)^T\in\mathbb C^{n\times m},\qquad (A^*)_{ij}=\overline{a_{ji}}.$$

$A^H$로 표기하기도 한다. 실수행렬에서는 $A^*=A^T$이다. 여인수행렬의 전치를 의미하는 $\operatorname{adj}(A)$와도 구별해야 한다.

**예제.**

$$A=\begin{pmatrix}1+i&2-3i\\4&i\end{pmatrix},\qquad A^*=\begin{pmatrix}1-i&4\\2+3i&-i\end{pmatrix}.$$

**정리 (켤레전치의 성질).** 크기가 호환되는 복소행렬 $A,B$와 $c\in\mathbb C$에 대해

$$ (A^*)^*=A,\qquad (A\pm B)^*=A^*\pm B^*,\qquad (cA)^*=\bar c A^*,\qquad (AB)^*=B^*A^*.$$

**증명.** 켤레와 전치의 성질을 연속 적용하면 $(AB)^*=\overline{(AB)^T}=\overline{B^TA^T}=\bar B^T\bar A^T=B^*A^*$이다. 나머지 식은 성분별 계산으로 확인할 수 있다. $\square$

표준 복소내적에 대해 $A:\mathbb C^n\to\mathbb C^m$의 수반사상은 $A^*:\mathbb C^m\to\mathbb C^n$으로 표현된다. 실제로

$$\langle Ax,y\rangle=(Ax)^*y=x^*A^*y=\langle x,A^*y\rangle.$$

이 항등식은 5.6절 스펙트럼 정리의 불변부분공간 및 고유벡터 직교성 증명에 사용된다.

## 5.1. 고윳값, 고유공간, 특성다항식

**정의.** 정사각행렬 $A$에 대해 $Av=\lambda v$인 $v\ne0$가 존재하면 $\lambda$를 고윳값, $v$를 고유벡터라 한다. 고유공간은 $E_\lambda=\ker(A-\lambda I)$이다. 고유공간은 영벡터를 포함하지만 영벡터 자체는 고유벡터가 아니다.

특성다항식은 $\chi_A(t)=\det(tI-A)$이다. $\lambda$가 고윳값일 필요충분조건은 $\chi_A(\lambda)=0$이다. 이는 $A-\lambda I$의 핵이 자명하지 않다는 조건과 가역성 정리에서 따른다.

복소수에서는 대수학의 기본정리에 의해 $n$개의 근이 대수적 중복도를 포함하여 존재한다. 실수에서는 특성다항식이 실수 근으로 분해되지 않을 수 있다. 예컨대 90도 평면 회전행렬은 실수 고윳값이 없다.

실수 행렬 $A$에서 $Av=\lambda v$이면 켤레를 취하여 $A\bar v=\bar\lambda\bar v$를 얻는다. 따라서 비실수 고윳값은 켤레쌍으로 나타난다. 실수 고윳값이면 실수 고유벡터를 선택할 수 있으나 모든 복소 고유벡터가 실수라는 뜻은 아니다. 또한 $\chi_{A^T}=\chi_A$이므로 전치행렬은 같은 고윳값을 갖지만 같은 고유벡터를 가질 필요는 없다.

### 실수행렬의 복소 고윳값과 켤레쌍에 관한 정리

**정리.** $A\in\mathbb R^{n\times n}$, $v\in\mathbb C^n\setminus\{0\}$, $\lambda\in\mathbb C$에서 $Av=\lambda v$라면 $A\bar v=\bar\lambda\bar v$이다. 특히 $\lambda$가 비실수이면 $\bar\lambda\ne\lambda$이고, 두 값은 대수적 중복도와 기하적 중복도가 각각 같다.

**증명.** $A=\bar A$이므로 $\overline{Av}=\bar A\bar v=A\bar v=\bar\lambda\bar v$이다. $v\ne0$이면 $\bar v\ne0$이다. 특성다항식은 실수 계수이므로 $\chi_A(\bar\lambda)=\overline{\chi_A(\lambda)}=0$이고 근의 중복도도 같다. 켤레사상은 $E_\lambda$와 $E_{\bar\lambda}$ 사이에서 전단사 켤레선형사상이므로 독립인 기저를 독립인 기저로 보내며 두 공간의 복소차원도 같다. $\square$

**따름정리.** $\lambda\in\mathbb R$인 경우 $v=a+ib$를 대입하면 $Aa+iAb=\lambda a+i\lambda b$이다. 실수부와 허수부를 각각 비교하여 $Aa=\lambda a$, $Ab=\lambda b$를 얻는다. $a,b$ 중 적어도 하나가 영이 아니므로 실수 고유벡터를 선택할 수 있다. 이 결과에는 $\lambda>0$이라는 조건이 필요하지 않다.

**예제.** $A=\begin{pmatrix}0&-1\\1&0\end{pmatrix}$에서 $\lambda^2+1=0$이므로 복소 고윳값은 $i,-i$이다. 각각 $v=(1,-i)^T$, $\bar v=(1,i)^T$를 고유벡터로 택할 수 있다. $\mathbb R$ 위에서는 고유벡터가 없지만 $\mathbb C$ 위에서는 독립인 두 고유벡터가 있어 대각화가 가능하다.

**2차 실수행렬의 판별식.** $\chi_A(t)=t^2-\operatorname{tr}(A)t+\det A$이므로 $\Delta=(\operatorname{tr}A)^2-4\det A<0$이면

$$\lambda_{1,2}=\frac{\operatorname{tr}A\pm i\sqrt{-\Delta}}{2}$$

인 서로 다른 비실수 켤레쌍을 갖는다. 이 식은 06 원본의 켤레 고윳값 연습문제에서 사용된다.

**정리.** 다항식 $p$에 대해 $Av=\lambda v$이면 $p(A)v=p(\lambda)v$이다. 귀납적으로 $A^kv=\lambda^kv$를 얻고 선형결합하면 된다. 특히 $cA$, $A^k$, 가역일 때 $A^{-1}$의 대응 고윳값은 각각 $c\lambda$, $\lambda^k$, $\lambda^{-1}$이다.

### 고윳값의 존재조건과 다항식에 의한 변화

자기사상 $T:V\to V$가 영이 아닌 벡터 $v$에 대해 $T(v)=\lambda v$를 만족하면 그 1차원 방향이 보존된다. $\lambda=0$은 그 방향이 영벡터로 붕괴한다는 의미다. 일반 벡터는 여러 고유방향의 결합일 수 있으며, 모든 행렬이 고유벡터만으로 기저를 구성할 수 있는 것은 아니다.

정사각행렬의 고윳값 여부는 $Av=\lambda v$ ($v\ne0$)와 $(A-\lambda I)v=0$ 사이의 동치로부터 시작한다. 비자명한 핵, 비가역, 행렬식 0은 3장 정리에 의해 동치다. 대우로 $\lambda$가 고윳값이 아니면 $A-\lambda I$가 가역이다.

다항식 $p(t)=\sum_{k=0}^s c_kt^k$에 대해 $p(A)v=\sum_kc_kA^kv=\sum_kc_k\lambda^kv=p(\lambda)v$이다. 이는 원래 고유벡터가 새로운 행렬의 고유벡터로 남는다는 뜻이지 두 행렬의 고유공간 집합이 항상 같다는 뜻은 아니다. 예컨대 $A=\operatorname{diag}(1,-1)$에서 $A^2=I$이므로 원래의 두 고유공간이 하나로 합쳐진다. $c=0$인 스칼라배에서도 같은 일이 발생한다. 행렬 지수함수는 $e^Av=e^\lambda v$이다. 복소수에서 $e^{\lambda_1}=e^{\lambda_2}$일 수 있어 역시 역방향의 고유벡터 일치가 보장되지 않는다.

>### 고윳값의 합과 곱
>$n \times n$ 행렬 $A$의 고윳값을 $\lambda_1, \lambda_2, \dots, \lambda_n$이라 하면 (중복도 포함)
>
>**고윳값의 합:**
>
>$$\sum_{i=1}^n \lambda_i = \text{tr}(A)$$
>
>여기서 $\text{tr}(A)$는 대각합(trace), 즉 대각성분들의 합이다.
>
>**고윳값의 곱:**
>
>$$\prod_{i=1}^n \lambda_i = \det(A)$$
>
>**증명 스케치:**  
>고유다항식 $\det(\lambda I - A)$는 $n$차 다항식이며 $\det(\lambda I - A) = (\lambda - \lambda_1)(\lambda - \lambda_2) \cdots (\lambda - \lambda_n)$ 로 인수분해된다.
>
>이를 전개하면
>- $\lambda^{n-1}$의 계수는 $-(\lambda_1 + \lambda_2 + \cdots + \lambda_n)$
>- 상수항은 $(-1)^n \lambda_1 \lambda_2 \cdots \lambda_n$
>
>한편 $\det(\lambda I - A)$를 직접 계산하면
>- $\lambda^{n-1}$의 계수는 $-\text{tr}(A)$
>- 상수항은 $(-1)^n \det(A)$
>
>따라서 계수를 비교하면 위의 결과를 얻는다.
>
>--- 
>
>추가 성질:
>
>실수 대칭행렬에서는 $\text{tr}(A^TA)=\sum_{i=1}^n\lambda_i^2$이다. 일반 행렬에서는 이 식이 성립하지 않는다. 복소 정규행렬에서는 $\text{tr}(A^*A)=\sum_{i=1}^n|\lambda_i|^2$이며, 임의의 행렬에서는 $\text{tr}(A^*A)$가 특잇값 제곱의 합이다 (5.7절).
>
>가역인 행렬에 대해서는 $\text{tr}(A^{-1}) = \sum_{i=1}^n \lambda_i^{-1}$이다.
>
>
>### 고윳값 관련 성질들
>
>$A\in\mathbb F^{n\times n}$, $\lambda\in\mathbb F$에 대하여 다음 명제들은 모두 동치다.
>
>$$
>\boxed{
>\begin{aligned}
>&(1)\ \lambda\text{는 }A\text{의 고윳값이다}\\
>\Longleftrightarrow\;&(2)\ \ker(A-\lambda I)\neq\{\mathbf0\}\\
>\Longleftrightarrow\;&(3)\ A-\lambda I\text{는 가역행렬이 아니다}\\
>\Longleftrightarrow\;&(4)\ \det(A-\lambda I)=0.
>\end{aligned}}
>$$
>
>따라서 그 대우로
>
>$$
>\boxed{
>\lambda\text{가 }A\text{의 고윳값이 아니다}
>\iff A-\lambda I\text{는 가역행렬이다}
>}
>$$
>
>가 성립한다.
>
>---
>
>1. 고윳값과 영공간의 관계
>
>고윳값의 정의에 따르면 $\lambda$가 $A$의 고윳값이라는 것은 영이 아닌 벡터 $\mathbf v$가 존재하여 $A\mathbf v=\lambda\mathbf v$ 를 만족한다는 뜻이다.  
>이 식을 이항하면 $A\mathbf v-\lambda\mathbf v=0.$ 그리고 $\lambda\mathbf v=\lambda I\mathbf v$이므로 $(A-\lambda I)\mathbf v=0.$
>
>따라서 $\lambda$ 가 고윳값 이라는 것은 정확히 $\mathbf v\neq0,\quad \mathbf v\in\ker(A-\lambda I)$ 인 벡터가 존재한다는 뜻이다. 즉,
>
>$$
>\boxed{
>\lambda\text{가 }A\text{의 고윳값} \iff \ker(A-\lambda I)\neq\{\mathbf0\}
>}
>$$
>
>---
>
>2. 영공간이 자명하지 않으면 왜 비가역인가
>
>일반적인 정사각행렬 $B\in\mathbb F^{n\times n}$를 생각하자. 먼저 $B$가 가역행렬이라고 가정하자. 만약 $B\mathbf v=0$ 이면 $B^{-1}B\mathbf v=B^{-1}0$ 이므로 $\mathbf v=0$ 이다. 즉, 가역행렬의 영공간은 반드시 $\ker(B)=\{\mathbf0\}$ 이다. 그러므로 그 대우에 의해 $\ker(B)\neq\{\mathbf0\} \Rightarrow B\text{는 가역이 아니다}$
>
>반대 방향도 증명할 수 있다. $\ker(B)=\{\mathbf0\}$라고 하자. 이는 선형사상
>
>$$
>T_B:\mathbb F^n\to\mathbb F^n,\quad T_B(\mathbf v)=B\mathbf v
>$$
>
>가 단사라는 뜻이다.
>
>rank-nullity 정리에 의해 $\dim\ker(B)+\text{rank}(B)=n$ 이다. $\dim\ker(B)=0$이므로 $\text{rank}(B)=n.$ 따라서 $B$의 상공간은 $n$차원이고, $\text{Im}(B)=\mathbb F^n$ 이다. 즉, $T_B$는 전사다. 결국 $T_B$는 일대일 대응이므로 역선형사상이 존재한다. 따라서 $B$는 가역이다.
>
>그러므로 $\ker(B)=\{\mathbf0\} \iff B\text{는 가역이다}$ 이며, 동치의 부정을 취하면
>
>$$
>\boxed{
>\ker(B)\neq\{\mathbf0\} \iff B\text{는 가역이 아니다}
>}
>$$
>
>이다. 여기서 $B=A-\lambda I$를 대입하면
>
>$$
>\boxed{
>\ker(A-\lambda I)\neq\{\mathbf0\} \iff A-\lambda I\text{는 가역이 아니다}
>}
>$$
>
>를 얻는다.
>
>---
>
>3. 행렬식과 가역성의 관계
>
>정사각행렬 $B$에 관한 가역행렬 정리에 의해 $B$ 가 가역 $\iff \det(B)\neq0$ 이다. 따라서 $B$ 가 비가역 $\iff \det(B)=0$
>
>$B=A-\lambda I$를 대입하면
>
>$$
>\boxed{
>A-\lambda I\text{가 비가역} \iff \det(A-\lambda I)=0
>}
>$$
>
>따라서 특성방정식 $\det(A-\lambda I)=0$ 의 해가 바로 $A$의 고윳값이 된다.
>
>---
>
>4.  $\lambda$ 가 고윳값이 아니면 $A-\lambda I$ 는 가역이다 
>
>$\lambda$가 $A$의 고윳값이 아니라고 가정한다. 그러면 고윳값의 정의에 의해 $A\mathbf v=\lambda\mathbf v$ 를 만족하는 영이 아닌 벡터 $\mathbf v$가 존재하지 않는다. 그런데
>
>$A\mathbf v=\lambda\mathbf v \iff (A-\lambda I)\mathbf v=0$ 이므로 $(A-\lambda I)\mathbf v=0$ 의 해는 $\mathbf v=0$뿐이다. 따라서
>
>$$
>\ker(A-\lambda I)=\{\mathbf0\}.
>$$
>
>rank-nullity 정리에 의해 $\text{rank}(A-\lambda I) =n-\dim\ker(A-\lambda I) =n.$  
>즉, $A-\lambda I$는 완전계수 정사각행렬이므로 가역이다. 따라서
>
>$$
>\boxed{
>\lambda\text{가 고윳값이 아니면 } A-\lambda I\text{는 가역이다}
>}
>$$
>
>---
>5. 일반 행렬에서 서로 다른 고윳값에 대응하는 고유벡터들은 선형독립이지만, 반드시 직교하지는 않는다. 실수 대칭행렬 또는 복소 정규행렬이면 서로 다른 고윳값의 고유벡터들은 서로 직교한다.
>
>---
>
>6. $A$가 $n\times n$ 정사각행렬이고 $C$가 가역행렬이면, $A$와 $CAC^{-1}$는 같은 특성다항식과 같은 고윳값을 갖는다. 특히 $C$가 직교행렬이면 $C^{-1}=C^T$이므로 $A$와 $CAC^T$는 같은 고윳값을 갖는다. 


### 멱등행렬과 직교행렬의 고유치
**정리 1 (직교행렬의 고유치):**  
FIXME: 직교행렬의 고윳값은 반드시 \(\pm1\)이라는 주장

$A$가 $n \times n$ 직교행렬이면, $A$의 고유치는 $\pm 1$이다.

**설명:**  
직교행렬 $A$는 $AA^T = A^TA = I$를 만족한다. $\lambda$가 고유치, $\mathbf{v}$가 대응하는 고유벡터라면 $A\mathbf{v} = \lambda\mathbf{v}$이다.

**정리 2 (멱등행렬의 고유치):**  
$n \times n$ 차 멱등행렬(idempotent matrix) $B$ (즉, $B^2 = B$)의 고유치는 0 또는 1이다.

**설명:**  
$B\mathbf{v} = \lambda\mathbf{v}$이면 $B^2\mathbf{v} = \lambda^2\mathbf{v}$이다. $B^2 = B$이므로 $B\mathbf{v} = \lambda^2\mathbf{v}$이다. 따라서 $\lambda\mathbf{v} = \lambda^2\mathbf{v}$이므로 $\lambda(\lambda - 1) = 0$, 즉 $\lambda = 0$ 또는 $\lambda = 1$이다.

**정리 3 (멱등행렬의 고유치와 계수):**  
$B$가 계수(rank) $r$을 갖는 $n \times n$ 차 멱등행렬이라면:
- $B$는 정확히 $r$개의 1을 고유치로 갖는다 (1의 대수적 중복도는 $r$)
- 0의 대수적 중복도는 $n - r$이다

**설명:**  
멱등행렬의 경우 $\text{rank}(B) = \text{tr}(B)$가 성립한다. 고유치의 합이 대각합과 같으므로, 1이 $r$개, 0이 $n-r$개 존재한다.

### 대칭 비음정치행렬의 고유치
**정의:**  
- 양정치행렬(positive definite): 모든 $\mathbf{x} \neq \mathbf 0$에 대해 $\mathbf{x}^TA\mathbf{x} > 0$
- 양반정치행렬(positive semidefinite): 모든 $\mathbf{x}$에 대해 $\mathbf{x}^TA\mathbf{x} \geq 0$
- 비음정치행렬: 양반정치행렬과 동일한 의미

**정리 4 (양정치행렬의 필요충분조건):**  
대칭행렬 $A$가 양정치행렬이 되는 필요충분조건은 $A$의 모든 고유치가 양수인 것이다.

**증명**: 대칭행렬은 대각화 가능하고, $A = Q\Lambda Q^T$ (스펙트럼 정리)에서 $\Lambda = \text{diag}(\lambda_1, \ldots, \lambda_n)$이고 $Q$는 직교행렬이면, $x^TAx = x^TQ\Lambda Q^Tx = y^T\Lambda y = \sum \lambda_i y_i^2$ (여기서 $y = Q^Tx$는 치환)이다. 모든 $x \neq 0$에 대해 $x^TAx > 0$ $\Leftrightarrow$ 모든 $\lambda_i > 0$

* **모든 주 소행렬식(leading principal minor)이 양수이다**   
  **증명**: $k \times k$ 좌상단 부분행렬 $A_k$는 양정치이고, 귀납적으로 $\det(A_k) > 0$임을 보인다. (Sylvester 판정법)

* **$A = B^TB$로 표현될 때 $B$가 열 최대계수 행렬이다**   
  **증명**: $A$가 양정치이면 $A = Q\Lambda Q^T$에서 $B = Q\Lambda^{1/2}$로 놓으면 $B^TB = \Lambda^{1/2}Q^TQ\Lambda^{1/2} = A$. $B$의 계수는 $\Lambda^{1/2}$의 0이 아닌 대각원소 개수이며, 모든 $\lambda_i > 0$이므로 $\text{rank}(B) = n$ (열 최대계수)

* **$\Sigma = \Sigma^{1/2} (\Sigma^{1/2})^T$ 인 실수가 원소인 대칭행렬 $\Sigma^{1/2}$가 존재한다**    
  **증명**: 위의 세 번째 조건과 동일하다. $\Sigma^{1/2}$는 $A$의 제곱근 행렬이고, 대칭인 양정치 행렬의 제곱근 역시 대칭 양정치이다.

**정리 5 (양반정치행렬의 필요충분조건 1):**  
$A$가 대칭행렬일 때, $A$가 양반정치행렬이 될 필요충분조건은 $A$의 모든 고유치가 0 이상이고, 적어도 하나의 고유치는 0인 것이다.
FIXME: 	양반정치행렬은 반드시 영인 고윳값을 가진다는 주장


**정리 6 (비음정치행렬의 필요충분조건 2):**  
$A$가 대칭행렬일 때, $A$가 비음정치행렬이 될 필요충분조건은 $A$의 모든 주소행렬식(principal minor)이 0 이상인 것이다.


### 직적과 직합의 고유치
#### 크로네커 곱의 고유치
**정리 (직적의 고유치):**  
$A$가 $m \times m$ 행렬, $B$가 $n \times n$ 행렬이라 하자. $\lambda$와 $\mathbf{x}$가 $A$의 고유치와 그에 대응하는 고유벡터를, $\mu$와 $\mathbf{y}$가 $B$의 고유치와 그에 대응하는 고유벡터를 나타낸다고 하자. 그러면:
- $\lambda\mu$는 $A \otimes B$의 고유치가 된다.
- $\mathbf{x} \otimes \mathbf{y}$는 대응하는 고유벡터이다.

**증명:** 
 
$$
(A \otimes B)(\mathbf{x} \otimes \mathbf{y}) = (A\mathbf{x}) \otimes (B\mathbf{y}) = (\lambda\mathbf{x}) \otimes (\mu\mathbf{y}) = \lambda\mu(\mathbf{x} \otimes \mathbf{y})
$$

**따름정리 (크로네커 곱의 계수):** 
 
$$\text{rank}(A \otimes B) = \text{rank}(A) \times \text{rank}(B)$$

#### 직합의 고유치
**정리 (직합의 고유치):**  
$A$가 $m \times m$ 행렬, $B$가 $n \times n$ 행렬이라 하자. $\lambda$와 $\mathbf{x}$가 $A$의 고유치와 그에 대응하는 고유벡터를, $\mu$와 $\mathbf{y}$가 $B$의 고유치와 그에 대응하는 고유벡터를 나타낸다고 하자. 그러면:

FIXME: 직합의 고윳값이 \(\lambda+\mu\)라는 주장
- $\lambda + \mu$는 $A \oplus B$의 고유치가 된다.
- $\mathbf{x} \oplus \mathbf{y}$는 대응하는 고유벡터이다.

**설명:**  
직합 $A \oplus B = \begin{pmatrix} A & 0 \\ 0 & B \end{pmatrix}$는 블록 대각행렬이므로, $A \oplus B$의 고유치는 $A$의 고유치와 $B$의 고유치의 합집합이다.

### AB, BA의 고유치 관계
FIXME: 	\(AB,\ BA\)의 특성다항식 관계에서 부호 오류

**정리 (AB와 BA의 고유치 관계):**  
$A$를 $m \times n$ 행렬, $B$를 $n \times m$ 행렬이라 하자. ($n \geq m$)

**(1) 고유다항식의 관계:**

$$|\lambda I_n - BA| = (-\lambda)^{n-m}|\lambda I_m - AB|$$

**(2) 0이 아닌 고유치의 일치:**
- $BA$의 0이 아닌 고유치들은 $AB$의 0이 아닌 고유치들과 정확히 일치한다.
- 각 0이 아닌 고유치의 대수적 중복도도 $AB$와 $BA$에서 동일하다.

**(3) 정사각행렬의 경우:**  
$m = n$이면, $BA$의 모든 고유치(0 포함)는 $AB$의 고유치와 같다.

**설명:**
- $AB$와 $BA$는 일반적으로 서로 다른 크기의 행렬이지만, 0이 아닌 고유치는 공유한다.
- $n > m$인 경우, $BA$는 추가로 $(n-m)$개의 0을 고유치로 갖는다.
- 고유벡터는 일반적으로 다르다.

**증명 개요 (2번 성질):**  
$\lambda \neq 0$가 $AB$의 고유치이고 $\mathbf{v}$가 대응하는 고유벡터라 하자. 즉, $AB\mathbf{v} = \lambda\mathbf{v}$.

양변에 왼쪽에서 $B$를 곱하면

$$B(AB\mathbf{v}) = B(\lambda\mathbf{v})$$

$$(BA)(B\mathbf{v}) = \lambda(B\mathbf{v})$$

$\lambda \neq 0$이므로 $\mathbf{v} \neq \mathbf 0$이고, 따라서 $B\mathbf{v} \neq \mathbf 0$이다.
즉, $B\mathbf{v}$는 $BA$의 고유치 $\lambda$에 대응하는 고유벡터이다.

역방향도 유사하게 증명되므로, $AB$와 $BA$는 같은 0이 아닌 고유치를 공유한다. $\square$

**응용 예:**
- Trace 관계: $\text{tr}(AB) = \text{tr}(BA)$ (크기가 달라도 성립)
- 순환 행렬의 고유치 분석
- 특이값 분해에서 $A^TA$와 $AA^T$의 관계


## 5.2. 닮음과 불변량

$B=P^{-1}AP$ ($P$ 가역)이면 $A,B$는 닮음 (similarity) 관계다. 동일한 선형사상의 서로 다른 기저표현이다.

$$tI-B=P^{-1}(tI-A)P.$$

따라서 특성다항식, 고윳값과 대수적 중복도, 행렬식, 대각합, 계수가 불변이다. 핵의 차원도 보존되므로 기하적 중복도도 같다. 일반적인 행렬의 원소나 유클리드 노름은 닮음 아래 불변이 아니다.

### 닮음 불변량의 목록과 증명

$B=P^{-1}AP$에 대해 다음 불변량을 구분한다.

| 불변량 | 근거 |
|---|---|
| 크기, 가역성 | $P$ 가역이고 정사각 크기가 동일하다. |
| 계수, 널리티 | 좌우 가역행렬은 차원을 보존한다. |
| 특성다항식, 행렬식 | $tI-B=P^{-1}(tI-A)P$이다. |
| 고윳값, 대수적 중복도 | 특성다항식이 같기 때문이다. |
| 고유공간 차원, 기하적 중복도 | $B-\lambda I=P^{-1}(A-\lambda I)P$이므로 핵 차원이 같다. |
| 대각합 | 순환 성질로 $\operatorname{tr}(P^{-1}AP)=\operatorname{tr}A$이다. |
| 최소다항식 | $p(B)=P^{-1}p(A)P$이므로 소멸다항식 집합이 같다. |

고유공간 자체가 같다는 뜻은 아니다. $Av=\lambda v$이면 $B(P^{-1}v)=\lambda P^{-1}v$이므로 $E_\lambda(B)=P^{-1}E_\lambda(A)$이다. 정규직교 기저변환은 닮음의 특수한 경우이며, 일반 가역 기저변환과 달리 내적, 거리, 특잇값도 보존한다. 합동 $P^*AP$은 일반적으로 닮음이 아니며 고윳값을 보존하지 않는다.

## 5.3. 대각화

**정리.** $A=PDP^{-1}$ ($D$ 대각, $P$ 가역)일 필요충분조건은 $A$가 $n$개의 독립인 고유벡터를 가진다는 것이다.

**증명.** $AP=PD$는 각 열 $p_i$에 대해 $Ap_i=d_{ii}p_i$라는 뜻이다. $P$의 가역성은 열들의 독립성과 동치다. $\square$

**정리.** 서로 다른 고윳값에 대응하는 고유벡터들은 선형독립이다.

**증명.** 최소 개수의 비자명한 종속관계 $\sum_{i=1}^k c_iv_i=0$가 존재한다고 가정한다. $A-\lambda_kI$를 적용하면 $\sum_{i<k}c_i(\lambda_i-\lambda_k)v_i=0$이다. 계수들이 영이 아니므로 더 짧은 종속관계가 생겨 최소성에 모순이다. $\square$

대수적 중복도 $a_\lambda$는 특성다항식에서 $(t-\lambda)$의 지수이며, 기하적 중복도 $g_\lambda=\dim E_\lambda$이다. $1\le g_\lambda\le a_\lambda$이다. 증명은 고유공간 기저를 전체 기저로 확장하면 표현행렬의 좌상단에 $\lambda I_{g_\lambda}$가 있고 좌하단 블록이 0이 되어 특성다항식이 $(t-\lambda)^{g_\lambda}$로 나누어진다는 사실을 이용한다.

특성다항식이 $F$에서 일차인수로 완전히 분해될 때, 대각화 가능성은 모든 고윳값에서 $g_\lambda=a_\lambda$인 것과 동치다. 서로 다른 고유공간들의 합은 직합이므로 전체 차원까지 합해지는지 확인하면 된다.

**반례.** $A=\begin{pmatrix}1&1\\0&1\end{pmatrix}$의 고윳값 1은 대수적 중복도 2이지만 고유공간은 $\operatorname{span}(e_1)$이므로 대각화할 수 없다.

### 대각화의 판정 절차와 예제

우선 특성다항식을 인수분해해 고윳값별 대수적 중복도를 얻는다. 각 $\lambda$에 대해 $(A-\lambda I)x=0$을 풀어 고유공간의 기저와 차원을 구한다. 기하적 중복도의 총합이 $n$인 경우에만 고유기저를 만들 수 있다. $r(A-\lambda I)=n-a_\lambda$인지는 차원정리로 같은 판정이다. 서로 다른 고윳값이 $n$개이면 충분하지만 필요하지는 않다. $I_n$의 고윳값은 단 하나지만 대각화된다.

**예제.** $A=\begin{pmatrix}2&1\\0&3\end{pmatrix}$의 고윳값은 2와 3이고 각각 $(1,0)^T,(1,1)^T$를 고유벡터로 선택할 수 있다. 이들은 독립이지만 내적이 1이므로 직교하지 않는다. $P=\begin{pmatrix}1&1\\0&1\end{pmatrix}$, $D=\operatorname{diag}(2,3)$이라 하면 $AP=PD$이고 $A=PDP^{-1}$이다. $A^k=PD^kP^{-1}$이므로 $A^k=\begin{pmatrix}2^k&3^k-2^k\\0&3^k\end{pmatrix}$이다. 행렬의 대각화는 거듭제곱 계산을 스칼라 거듭제곱으로 환원한다.

대수적 중복도보다 기하적 중복도가 작은 고윳값이 있으면 결손행렬 (defective matrix)이다. 단, 특성다항식이 현재의 체에서 완전히 분해되지 않을 경우에는 실수/복소수에서의 대각화 가능성을 별도로 확인해야 한다. '정규행렬(normal)'은 자기수반과 교환하는 행렬을 의미하며 '정칙행렬(regular, nonsingular)'은 가역행렬을 의미하므로 용어를 서로 혼용하지 않는다.

$n \times n$ 대칭행렬 $A$를 대각화하는 단계:

**단계 1**: $\det(A - \lambda I) = 0$을 풀어 고윳값 $\lambda_1, \lambda_2, \ldots, \lambda_n$을 구한다.

**단계 2**: 각 고윳값 $\lambda_i$에 대해 $(A - \lambda_i I)\mathbf{x} = 0$을 풀어 고유벡터를 구한다.

**단계 3**: 중복된 고윳값(중복도가 2 이상)에 대해 그람-슈미트 정규직교화를 수행한다.

**단계 4**: 모든 고유벡터를 정규화(단위벡터로)하여 정규 고유벡터를 얻는다:

$$\mathbf{q}_i = \frac{\mathbf{v}_i}{\|\mathbf{v}_i\|}$$

**단계 5**: 정규 고유벡터들을 열로 하는 직교행렬 $Q = [\mathbf{q}_1 \ \mathbf{q}_2 \ \cdots \ \mathbf{q}_n]$를 구성한다.

**단계 6**: 고윳값을 대각원소로 하는 대각행렬 $\Lambda = \text{diag}(\lambda_1, \lambda_2, \ldots, \lambda_n)$를 구성한다.

**결과**: $A = Q\Lambda Q^T$

##### 10.3.1.3. 예제: $2 \times 2$ 대칭행렬의 대각화

**예제**: $A = \begin{pmatrix} 1 & 2 \\ 2 & 1 \end{pmatrix}$를 대각화하시오.

**1단계**: 고윳값 구하기

$$
\begin{gathered}
\det(A - \lambda I) = \det\begin{pmatrix} 1-\lambda & 2 \\ 2 & 1-\lambda \end{pmatrix} \\
= (1-\lambda)^2 - 4 = \lambda^2 - 2\lambda - 3 = (\lambda 
- 3)(\lambda + 1) = 0
\end{gathered}
$$

따라서 $\lambda_1 = 3$, $\lambda_2 = -1$

**2단계**: 고유벡터 구하기  
$\lambda_1 = 3$일 때:

$$(A - 3I)\mathbf{x} = \begin{pmatrix} -2 & 2 \\ 2 & -2 
\end{pmatrix}\begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = 0$$

$-2x_1 + 2x_2 = 0 \Rightarrow x_1 = x_2$

고유벡터: $\mathbf{v}_1 = \begin{pmatrix} 1 \\ 1 \end{pmatrix}$

$\lambda_2 = -1$일 때:

$$(A + I)\mathbf{x} = \begin{pmatrix} 2 & 2 \\ 2 & 2 \end{pmatrix}\begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = 0$$

$2x_1 + 2x_2 = 0 \Rightarrow x_1 = -x_2$

고유벡터: $\mathbf{v}_2 = \begin{pmatrix} 1 \\ -1 \end{pmatrix}$

**3단계**: 정규화  

$$\mathbf{q}_1 = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 \\ 1 \end{pmatrix}, \quad \mathbf{q}_2 = \frac{1}{\sqrt{2}}
\begin{pmatrix} 1 \\ -1 \end{pmatrix}$$

**4단계**: 직교행렬과 대각행렬 구성  

$$Q = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}, \quad \Lambda = \begin{pmatrix} 3 & 0 \\ 
0 & -1 \end{pmatrix}$$

**검증**:

$$
\begin{gathered}
Q\Lambda Q^T = \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}\begin{pmatrix} 3 & 0 \\ 0 & -1 \end{pmatrix}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix} \\
= \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}\begin{pmatrix} 3 & 3 \\ -1 & 1 \end{pmatrix} = \frac{1}{2}\begin{pmatrix} 2 & 4 \\ 4 & 2 \end{pmatrix} = \begin{pmatrix} 1 & 2 \\ 2 & 1 \end{pmatrix} = A
\end{gathered}
$$

##### 10.3.1.4. 대칭행렬 대각화의 응용

**응용 1**: 이차형식의 표준형  
대칭행렬 $A$에 대한 이차형식 $Q(\mathbf{x}) = \mathbf{x}^TA\mathbf{x}$는 $A = Q\Lambda Q^T$를 이용하여:

$$Q(\mathbf{x}) = \mathbf{x}^TQ\Lambda Q^T\mathbf{x}$$

$\mathbf{y} = Q^T\mathbf{x}$로 치환하면 ($\mathbf{x} = Q\mathbf{y}$):

$$Q(\mathbf{x}) = \mathbf{y}^T\Lambda\mathbf{y} = \sum_{i=1}^{n} \lambda_i y_i^2$$

그러므로:
- 모든 $\lambda_i > 0 \Rightarrow A$는 양정치
- 모든 $\lambda_i \geq 0 \Rightarrow A$는 양반정치
- $\lambda_i$가 양수와 음수를 섞어가짐 $\Rightarrow A$는 부정치

**응용 2**: 행렬의 거듭제곱  

$$A^k = Q\Lambda^k Q^T = Q\begin{pmatrix} \lambda_1^k & & 
\\ & \ddots & \\ & & \lambda_n^k \end{pmatrix}Q^T$$

따라서 $A^k$를 효율적으로 계산할 수 있다.

**응용 3**: 행렬 함수  

$$f(A) = Qf(\Lambda)Q^T = Q\begin{pmatrix} f(\lambda_1) & & \\ & \ddots & \\ & & f(\lambda_n) \end{pmatrix}Q^T$$

예: $\sqrt{A}$, $\log(A) = Q\begin{pmatrix} \log\lambda_1 & & \\ & \ddots & \\ & & \log\lambda_n \end{pmatrix}Q^T$

**응용 4**: 주성분분석(PCA)  
공분산행렬 $\Sigma$를 대각화하면, 고유벡터 방향이 주성분 방향이 되고 고윳값이 분산을 나타낸다.

**응용 5**: 동역학계 안정성 분석  
선형 동역학계 $\frac{d\mathbf{x}}{dt} = A\mathbf{x}$ (단, $A$는 대칭)의 안정성은 고윳값의 부호로 판단한다.


## 5.4. Cayley–Hamilton 정리와 최소다항식

**정리.** $\chi_A(A)=0$이다 (Cayley–Hamilton).

**증명.** 다항식 환에서 $(tI-A)\operatorname{adj}(tI-A)=\chi_A(t)I$이다. $\operatorname{adj}(tI-A)=\sum_{j=0}^{n-1}t^jB_j$로 표현한다. 양변의 계수를 비교하면 각 $t^j$의 계수는 $B_{j-1}-AB_j=c_jI$이다 ($B_{-1}=B_n=0$). 각 식의 왼쪽에 $A^j$를 곱해 $j=0,\ldots,n$에 대해 합하면 좌변은 망원합으로 0이고 우변은 $\sum_j c_jA^j=\chi_A(A)$다. $\square$

**정의.** $m_A(A)=0$인 최고차항 계수 1의 다항식 중 차수가 최소인 것을 최소다항식이라 한다.

**정리.** $m_A$는 모든 소멸다항식 $p$를 나눈다. 특히 $m_A\mid\chi_A$이다.

**증명.** 나눗셈 알고리즘으로 $p=qm_A+r$, $\deg r<\deg m_A$라 쓰면 $r(A)=0$이다. 최소성 때문에 $r=0$이다. 이 논리로 최소다항식의 유일성도 얻는다. $\square$

최소다항식의 근은 정확히 고윳값이다. 고유벡터에 적용하면 $m_A(\lambda)=0$이다. 반대로 $m_A=(t-\lambda)q$이고 $A-\lambda I$가 가역이면 $q(A)=0$이어서 최소성에 모순이다.

**정리.** $A$가 $F$에서 대각화될 필요충분조건은 $m_A(t)$가 서로 다른 일차인수들의 곱인 것이다.

**증명.** 대각행렬에서는 각 서로 다른 대각원소를 근으로 갖는 최소다항식이 필요하다. 반대로 $m_A(t)=\prod_{i=1}^s(t-\lambda_i)$라 하면 Lagrange 다항식 $\ell_i(t)=\prod_{j\ne i}(t-\lambda_j)/(\lambda_i-\lambda_j)$는 $\sum_i\ell_i(t)=1$을 만족한다. 또 $(A-\lambda_iI)\ell_i(A)=0$이므로 모든 $v=\sum_i\ell_i(A)v$는 각 고유공간의 합으로 분해된다. 따라서 고유벡터 기저가 존재한다. $\square$

### Cayley–Hamilton 정리의 실제 사용 예제

$$M=\begin{pmatrix}0&1&0\\0&0&1\\1&-3&3\end{pmatrix}.$$

직접 특성다항식을 전개하면 $\chi_M(t)=t^3-3t^2+3t-1=(t-1)^3$이다. Cayley–Hamilton 정리에 따라 $M^3=3M^2-3M+I$이다. 여기에 $M$을 곱하면 $M^4=6M^2-8M+3I$, 다시 곱하면 $M^5=10M^2-15M+6I$이다. 따라서 $3M^5-5M^4=-5M+3I$이다. 고차 행렬곱을 수행하지 않아도 다항식의 나머지로 나타낼 수 있다.

최소다항식에 대해 소멸다항식 $p$가 $m_A$의 배수라는 방향과 그 역은 모두 필요하다. 역은 $p(t)=q(t)m_A(t)$이면 $p(A)=q(A)m_A(A)=0$이라는 식으로 확인한다. 특히 다항식의 나눗셈 표기 $f\mid g$는 $g=qf$인 다항식 $q$가 존재한다는 의미다. $A=I_n$에서 $m_A(t)=t-1$, $\chi_A(t)=(t-1)^n$이므로 두 다항식은 일반적으로 다르다. 멱등행렬이면 $m_P\mid t(t-1)$이다.

Lagrange 다항식에 의한 대각화 증명에서 $p_i(\lambda_j)=\delta_{ij}$, $\sum_i p_i(t)=1$은 각각 대입과 차수 비교(차수 $s-1$ 이하 다항식이 서로 다른 $s$개 근을 가지면 영다항식)를 통해 성립한다. 따라서 $P_i=p_i(A)$는 각 고유공간에 대한 사영이고 $P_i^2=P_i$, $P_iP_j=0$ ($i\ne j$), $\sum_iP_i=I$이다. 일반 대각화 가능 행렬에서는 이 사영들이 정사영일 필요는 없다. 정규행렬일 때만 고유공간들이 직교한다.

## 5.5. Jordan 표준형과 행렬함수 (심화)
유사표준형 (Jordan Canonical Form, canonical form under similarity, simiar canonical form)

**정리 (Jordan 표준형).** 특성다항식이 $F$에서 분해될 때 모든 정사각행렬은 Jordan 블록들의 직합과 닮음이다. 블록은 $J_k(\lambda)=\lambda I_k+N_k$이며 $N_k$는 첫 번째 위 대각선이 1인 멱영행렬이다. 블록의 크기와 개수는 순서를 제외하면 유일하다. 존재성과 유일성은 아래 일반화 고유공간 및 멱영사상의 사슬 기저 구성으로 증명한다.

일반화 고유공간 $\ker(A-\lambda I)^n$의 차원은 해당 고윳값의 대수적 중복도이고, Jordan 블록 수가 기하적 중복도다. 가장 큰 블록의 크기가 최소다항식에서 해당 인수의 지수다.

$N_k^k=0$이므로 $J^m=\sum_{j=0}^{\min(m,k-1)}\binom mj\lambda^{m-j}N^j$이다. 행렬 지수함수는 $e^A=\sum_{j\ge0}A^j/j!$이고, $e^{tJ}=e^{t\lambda}\sum_{j=0}^{k-1}t^jN^j/j!$이다. 따라서 $A=PJP^{-1}$이면 $e^{tA}=Pe^{tJ}P^{-1}$이며 선형 미분방정식 $\dot x=Ax$의 해는 $x(t)=e^{tA}x(0)$이다.

### Jordan 표준형의 상세한 구성 원리

특성다항식이 $F$에서 일차인수로 분해된다고 가정한다. 최소다항식을 $m_A(t)=\prod_{i=1}^s(t-\lambda_i)^{k_i}$라 하자. 서로소 다항식들의 Bezout 항등식으로 $1=\sum_i b_i(t)\prod_{j\ne i}(t-\lambda_j)^{k_j}$인 다항식 $b_i$를 얻는다. 행렬에 대입하면 임의의 벡터 $v$는 각 항 $b_i(A)\prod_{j\ne i}(A-\lambda_j I)^{k_j}v$의 합이며 그 항은 $\ker(A-\lambda_iI)^{k_i}$에 속한다. 이 항들은 다른 일반화 고유공간에서는 0이고 해당 공간에서는 항등이므로 합은 직합이다. 따라서 문제는 각 일반화 고유공간에 제한된 멱영사상 $N=A-\lambda_iI$의 표준형을 구하는 문제로 환원된다.

멱영사상 $N$에 대해 $K_j=\ker N^j$, $K_0=\{0\}$, $K_k=V$이며 $K_0\subseteq K_1\subseteq\cdots\subseteq K_k$이다. $N$은 $K_{j+1}/K_j$에서 $K_j/K_{j-1}$로 단사인 사상을 유도한다. 실제로 $v\in K_{j+1}$에서 $Nv\in K_{j-1}$이면 $N^jv=0$이라서 $v\in K_j$이다. 따라서 $d_j=\dim K_j-\dim K_{j-1}$는 감소하는 수열이다.

여기서 몫공간 $U/W$ ($W\subseteq U$)는 $u-u'\in W$인 벡터들을 같은 동치류로 취급하는 벡터공간이다. $[u]=u+W$로 표기하며 연산은 $[u]+[v]=[u+v]$, $a[u]=[au]$이다. $W$의 기저를 $U$의 기저로 확장하면 추가된 기저벡터들의 동치류가 $U/W$의 기저를 이루므로 $\dim(U/W)=\dim U-\dim W$이다. 위 유도사상은 $[v]_{K_j}\mapsto[Nv]_{K_{j-1}}$이며, 다른 대표벡터를 선택해도 대표벡터의 차는 $K_j$, 그 상의 차는 $K_{j-1}$에 속하므로 잘 정의된다.

가장 긴 사슬부터 기저를 선택한다. $K_k/K_{k-1}$의 기저 원상을 $v$로 선택하면 $N^{k-1}v,\ldots,Nv,v$는 길이 $k$의 사슬이다. 이 사슬들이 다음 몫공간 $K_{k-1}/K_{k-2}$에 만드는 독립 벡터 목록을 해당 몫공간의 기저로 확장한다. 추가 벡터는 길이 $k-1$ 사슬의 시작벡터가 된다. 같은 절차를 아래의 몫공간까지 반복한다. 유도사상의 단사성이 다음 단계에서 기존 사슬 벡터들의 독립성을 보장한다. 모든 단계에서 $K_j/K_{j-1}$의 기저가 만들어지므로, 전체 사슬 벡터를 모으면 $V$의 기저가 된다. 이 기저에서 각 사슬의 작용은 $Nw_1=0$, $Nw_{i+1}=w_i$인 Jordan 멱영블록이다. 이는 Jordan 존재성을 구성적으로 보이는 증명이다.

길이 $j$ 이상인 블록 하나는 $d_j$에 정확히 1만큼 기여한다. 따라서 정확히 길이 $j$인 블록 수는 $d_j-d_{j+1}$이다 ($d_{k+1}=0$). 각 $K_j$의 차원은 닮음 불변량이므로 이 수들은 유일하다. 일반화 고유공간별 블록들을 합하면 Jordan 표준형이 블록 순서를 제외하고 유일하다는 결과가 나온다.

**예제.** $J=\begin{pmatrix}2&1&0\\0&2&1\\0&0&2\end{pmatrix}$에서 $N=J-2I$는 $N^3=0$, $N^2\ne0$이다. $\dim\ker N=1$, $\dim\ker N^2=2$, $\dim\ker N^3=3$이므로 하나의 길이 3 사슬이 존재하고 $m_J(t)=(t-2)^3$이다. $J^h=2^hI+h2^{h-1}N+\binom h2 2^{h-2}N^2$이며 $e^{tJ}=e^{2t}(I+tN+t^2N^2/2)$이다.


>### 유사표준형의 응용
>**행렬의 거듭제곱 계산:**
>조르단 표준형을 이용하면 행렬의 거듭제곱을 효율적으로 계산할 수 있다.
>$A = PJP^{-1}$이면,
>
>$$A^n = PJ^nP^{-1}$$
>
>조르단 블록의 거듭제곱:
>
>$$J_i^n = \begin{pmatrix} 
>\lambda_i^n & \binom{n}{1}\lambda_i^{n-1} & \binom{n}{2}\lambda_i^{n-2} & \cdots \\
>& \lambda_i^n & \binom{n}{1}\lambda_i^{n-1} & \cdots \\
>& & \ddots & \ddots \\
>& & & \lambda_i^n
>\end{pmatrix}$$
>
>**미분방정식 시스템의 해:**
>선형 미분방정식 시스템 $\frac{d\mathbf{x}}{dt} = A\mathbf{x}$의 일반해는
>
>$$\mathbf{x}(t) = e^{At}\mathbf{x}(0)$$
>
>$A = PJP^{-1}$이면,
>
>$$e^{At} = Pe^{Jt}P^{-1}$$
>
>조르단 블록의 지수:
>
>$$e^{J_it} = e^{\lambda_i t}\begin{pmatrix} 
>1 & t & \frac{t^2}{2!} & \cdots \\
>& 1 & t & \cdots \\
>& & \ddots & \ddots \\
>& & & 1
>\end{pmatrix}$$
>
>**안정성 분석:**
>동적 시스템의 안정성은 조르단 표준형을 통해 분석할 수 있다.
>- 모든 고윳값의 실부가 음수이면 시스템은 안정적이다.
>- 하나라도 실부가 양수인 고윳값이 있으면 불안정하다.
>- 조르단 블록의 크기가 1보다 크고 고윳값이 0이면 임계적으로 불안정하다.

### 행렬함수와 동적 시스템의 안정성

행렬함수는 행렬을 입력으로 받아 스칼라·벡터·행렬을 반환할 수 있다. 다항식 $p(A)$나 지수함수 $e^A$는 정사각행렬에서 정의된다. 지수급수는 부분곱 노름에서 절대수렴하며 $e^0=I$, $AB=BA$이면 이항정리를 적용하여 $e^{A+B}=e^Ae^B$이다. 따라서 $(e^A)^{-1}=e^{-A}$이다. 교환하지 않는 두 행렬에서는 일반적으로 지수의 합을 곱으로 바꿀 수 없다.

$(I-A)\sum_{j=0}^{k-1}A^j=I-A^k$는 직접 전개로 성립한다. $I-A$가 가역이면 $\sum_{j=0}^{k-1}A^j=(I-A)^{-1}(I-A^k)$이다. $\rho(A)<1$이면 Jordan 블록마다 $h^j\lambda^{h-j}\to0$이므로 $A^h\to0$이고 무한합은 $(I-A)^{-1}$이다.

연속시간 선형 시스템 $\dot x=Ax$에서 $e^{tA}$의 미분은 $Ae^{tA}$이다. 모든 고윳값의 실부가 음수이면 지수 감쇠가 다항식 증가를 이겨 원점은 점근안정이다. 양의 실부 고윳값이면 불안정하다. 실부가 0인 고윳값의 블록이 모두 크기 1이고 나머지 실부는 음수이면 해가 유계여서 Lyapunov 안정이지만 일반적으로 점근안정은 아니다. 실부 0에 크기 2 이상의 블록이 있으면 다항식 증가로 불안정하다. 이산시간에서는 실부 대신 절댓값의 1보다 작음, 큼, 같음을 기준으로 구분한다.


>## (6) 대칭행렬 (Symmetric Matrix)
>실수 정사각행렬 $A$가 다음을 만족할 때 대칭행렬(symmetric matrix)이라고 한다:
>
>$$A = A^T$$
>
>### 대칭행렬의 고유치 성질
>**정리 1: 대칭행렬의 고유치는 모두 실수이다.**
>
>>**증명:**  
>>$A$를 실대칭행렬이라 하고, $\lambda$를 고유치, $\mathbf{v}$를 대응하는 고유벡터라 하자: $A\mathbf{v} = \lambda\mathbf{v}$
>>
>>양변에 켤레전치 $\overline{\mathbf{v}}^T$를 왼쪽에서 곱하면 $\overline{\mathbf{v}}^T A\mathbf{v} = \lambda \overline{\mathbf{v}}^T\mathbf{v}$
>>
>>한편, 좌변의 켤레전치를 취하면 $\overline{\mathbf{v}}^T A^T\mathbf{v} = \overline{\lambda} \overline{\mathbf{v}}^T\mathbf{v}$
>>
>>$A = A^T$이므로 $\overline{\mathbf{v}}^T A\mathbf{v} = \overline{\lambda} \overline{\mathbf{v}}^T\mathbf{v}$
>>
>>따라서 $\lambda \overline{\mathbf{v}}^T\mathbf{v} = \overline{\lambda} \overline{\mathbf{v}}^T\mathbf{v}$
>>
>>$\overline{\mathbf{v}}^T\mathbf{v} = \|\mathbf{v}\|^2 > 0$ 이므로 $\lambda = \overline{\lambda}$. 즉, $\lambda$는 실수이다. $\square$
>
>### 대칭행렬의 대각화
>**정리 2: 대칭행렬은 항상 대각화 가능하다.**
>
>**설명:**  
>실대칭행렬의 경우, 중복된 고유치가 있더라도 항상 $n$개의 선형독립인 고유벡터를 찾을 수 있다. 즉, 모든 고유치에 대해 기하적 중복도 = 대수적 중복도가 성립한다.
>
>### 대칭행렬의 고유벡터 직교성
>**정리 3: 대칭행렬의 서로 다른 고유치에 대응하는 고유벡터들은 서로 직교한다.**
>
>(일반행렬이면 고유벡터 직교가 보장이 안됬었음!)
>
>>**증명:**  
>>$\lambda_1 \neq \lambda_2$를 $A$의 서로 다른 고유치, $\mathbf{v}_1, \mathbf{v}_2$를 각각 대응하는 고유벡터라 하자.
>>
>>$$A\mathbf{v}_1 = \lambda_1\mathbf{v}_1, \quad A\mathbf{v}_2 = \lambda_2\mathbf{v}_2$$
>>
>>첫 번째 식의 양변에 $\mathbf{v}_2^T$를 왼쪽에서 곱하면 $\mathbf{v}_2^T A\mathbf{v}_1 = \lambda_1 \mathbf{v}_2^T\mathbf{v}_1$
>>
>>두 번째 식의 양변을 전치하면 $\mathbf{v}_2^T A^T = \lambda_2 \mathbf{v}_2^T$
>>
>>$A = A^T$이므로 $\mathbf{v}_2^T A = \lambda_2 \mathbf{v}_2^T$
>>
>>양변에 $\mathbf{v}_1$을 오른쪽에서 곱하면 $\mathbf{v}_2^T A\mathbf{v}_1 = \lambda_2 \mathbf{v}_2^T\mathbf{v}_1$
>>
>>따라서 $\lambda_1 \mathbf{v}_2^T\mathbf{v}_1 = \lambda_2 \mathbf{v}_2^T\mathbf{v}_1$
>>
>>$$(\lambda_1 - \lambda_2)\mathbf{v}_2^T\mathbf{v}_1 = 0$$
>>
>>$\lambda_1 \neq \lambda_2$이므로 $\mathbf{v}_2^T\mathbf{v}_1 = 0$  
>>즉, $\mathbf{v}_1 \perp \mathbf{v}_2$. $\square$
>
>**정리 : 대칭행렬의 계수는 0이 아닌 고유치의 개수와 같다.**
>
>>**증명:**  
>>$A = P\Lambda P^T$에서 $P$는 직교행렬이므로 계수가 $n$이다.
>>따라서
>>
>>$$\text{rank}(A) = \text{rank}(\Lambda) = \text{(0이 아닌 대각원소의 개수)} = \text{(0이 아닌 고유치의 개수)}$$
>
>**추가 성질:**
>- 대칭 양정치행렬: 모든 고윳값이 양수이며 따라서 $\text{rank}(A)=n$이다. 최대계수라는 조건만으로 양정치성은 보장되지 않는다.
>- 대칭 양반정치행렬: 모든 고윳값이 0 이상이며 계수는 양의 고윳값의 개수와 같다. 양반정치성이 이미 주어진 경우 최대계수와 양정치성이 동치다.
>- 음정치 행렬: 모든 고유치 < 0
>- 부정치 행렬: 양수와 음수 고유치가 모두 존재
>
>**중복 고유치의 경우:**  
>중복된 고유치에 대응하는 고유공간 내에서도 그람-슈미트 과정(Gram-Schmidt process)을 이용하여 서로 직교하는 고유벡터들을 선택할 수 있다.
>
>**보조정리:**  
>$n \times n$ 행렬 $B$에 대하여, $B\mathbf{x} = \mathbf 0$의 해공간에서 서로 직교하는 기저를 항상 찾을 수 있다.
>
>### 닮음과 직교변환의 고유치 불변성
>
>$A$를 $n \times n$ 행렬, $C$를 $n \times n$ 가역행렬이라 하자.
>
>**(1) 닮음 변환에서의 고유치 불변성:**
>행렬 $A$와 $CAC^{-1}$은 같은 고유치를 갖는다.
>
>>**증명:**
>>$\det(\lambda I - CAC^{-1}) = \det(C(\lambda I - A)C^{-1}) = \det(C)\det(\lambda I - A)\det(C^{-1}) = \det(\lambda I - A)$
>>
>>따라서 $A$와 $CAC^{-1}$의 고유다항식이 동일하므로, 고유치도 같다. $\square$
>
>**(2) 직교변환에서의 고유치 불변성:**
>$C$가 직교행렬(orthogonal matrix)이면, 즉 $CC^T = C^TC = I$를 만족하면, 행렬 $A$와 $CAC^T$는 같은 고유치를 갖는다.
>
>>**증명:**
>>직교행렬 $C$에 대해 $C^{-1} = C^T$이므로
>>
>>$$\det(\lambda I - CAC^T) = \det(\lambda I - CAC^{-1}) = \det(\lambda I - A)$$
>>
>>따라서 $A$와 $CAC^T$의 고유다항식이 동일하고, 고유치도 같다. $\square$
>
>**참고:**
>이 성질은 대칭행렬의 직교 대각화 $A = P\Lambda P^T$에서 $P$가 직교행렬이므로, $A$와 대각행렬 $\Lambda$가 같은 고유치를 갖는다는 사실을 설명한다.
>
>### 스펙트럼 분해 정리 (Spectral Decomposition Theorem)
>**정리 4 (스펙트럼 분해):**  
>$A$를 $n \times n$ 차 **대칭행렬** 이라 하자. 그러면 다음 식을 만족하는 직교행렬 $P$가 존재한다:
>
>$$A = P\Lambda P^T$$
>
>여기서
>- $\Lambda = \begin{pmatrix} \lambda_1 & & \\ & \ddots & \\ & & \lambda_n \end{pmatrix}$는 $A$의 $n$개 고유치들로 이루어진 대각행렬이고,
>- $P = (\mathbf{p}_1, \mathbf{p}_2, \dots, \mathbf{p}_n)$는 고유치들에 대응하는 정규직교 고유벡터들을 열벡터로 갖는 행렬이다.
>- $P^TP = PP^T = I$ (직교행렬 조건)
>
>**스펙트럼 분해의 다른 표현:**
>
>$$A = \sum_{i=1}^n \lambda_i \mathbf{p}_i\mathbf{p}_i^T$$
>
>- 대칭행렬은 고유벡터들이 이루는 정규직교 기저로 완전히 분해된다.
>- 각 항 $\lambda_i \mathbf{p}_i\mathbf{p}_i^T$는 $i$번째 고유방향으로의 스케일된 정사영을 나타낸다.
>
>### Thm.
>
>$A\in\mathbb R^{n\times n}$가 실수 대칭행렬이라고 하자. $A$의 고윳값을 대수적 중복도를 포함하여 $\lambda_1,\ldots,\lambda_n$이라고 하고 $\Lambda=\text{diag}(\lambda_1,\ldots,\lambda_n)$ 이라고 하자.
>
>그러면 $A$의 정규직교 고유벡터 $\mathbf p_1,\ldots,\mathbf p_n$을 열벡터로 갖는 직교행렬 $P=[\mathbf p_1:\mathbf p_2:\cdots:\mathbf p_n]$ 가 존재하여 $P^TAP=\Lambda$ 를 만족한다. 이때 $A\mathbf p_i=\lambda_i\mathbf p_i, \quad i=1,\ldots,n $ 이고 $P^TP=PP^T=I$ 이다.
>
>따라서 임의의 $\mathbf x\in\mathbb R^n$에 대해 $\mathbf w=P^T\mathbf x$ 라고 놓으면 $\mathbf x=P\mathbf w$ 이고, 이차형식은
>
>$$
>\boxed{
>q(\mathbf x) = \mathbf x^TA\mathbf x
>= \mathbf w^T\Lambda\mathbf w = \sum_{i=1}^n\lambda_iw_i^2
>}
>$$
>
>로 표현된다.
>
>$$
>\boxed{
>\exists P\text{ such that }\forall\mathbf x,\;
>\mathbf w=P^T\mathbf x
>\text{에 대해 }
>\mathbf x^TA\mathbf x =
>\mathbf w^T\Lambda\mathbf w
>}
>$$
>
>즉, $P$는 $A$에 의해 결정되며 모든 $\mathbf x$에 공통으로 사용할 수 있다.
>
>---
>임의의 $\mathbf x\in\mathbb R^n$을 선택하자. $P$가 직교행렬이므로 $\mathbf w=P^T\mathbf x$ 라고 정의할 수 있다. 양변 왼쪽에 $P$를 곱하면 $P\mathbf w = PP^T\mathbf x = \mathbf x.$
>
>이것을 이차형식에 대입하면
>
>$$
>\mathbf x^TA\mathbf x =(P\mathbf w)^TA(P\mathbf w) =\mathbf w^TP^TAP\mathbf w =\mathbf w^T\Lambda\mathbf w.
>$$
>
>$\Lambda$가 대각행렬이므로
>
>$$
>\begin{aligned}
>\mathbf w^T\Lambda\mathbf w
>&=
>\begin{pmatrix}
>w_1&\cdots&w_n
>\end{pmatrix}
>\begin{pmatrix}
>\lambda_1&&0\\
>&\ddots&\\
>0&&\lambda_n
>\end{pmatrix}
>\begin{pmatrix}
>w_1\\
>\vdots\\
>w_n
>\end{pmatrix}\\
>&= \lambda_1w_1^2+\cdots+\lambda_nw_n^2.
>\end{aligned}
>$$
>
>따라서
>
>$$
>\boxed{
>\mathbf x^TA\mathbf x
>= \lambda_1w_1^2+\cdots+\lambda_nw_n^2
>}
>$$
>
>2. $\mathbf w$의 의미
>
>$\mathbf x=P\mathbf w$를 열벡터 단위로 쓰면 $\mathbf x = w_1\mathbf p_1+\cdots+w_n\mathbf p_n$ 이다.
>
>즉, $w_i$는 $\mathbf x$를 고유벡터 기저로 표현했을 때의 좌표다. 양변에 $\mathbf p_i^T$를 곱하면 정규직교성에 의해 $w_i=\mathbf p_i^T\mathbf x$ 를 얻는다.
>
>따라서
>
>$$
>\boxed{
>\mathbf w=
>\begin{pmatrix}
>\mathbf p_1^T\mathbf x\\
>\vdots\\
>\mathbf p_n^T\mathbf x
>\end{pmatrix}
>= P^T\mathbf x
>}
>$$
>
>또한 직교변환은 길이를 보존하므로
>
>$$
>\begin{aligned}
>\|\mathbf x\|^2
>&=\mathbf x^T\mathbf x\\
>&=\mathbf w^TP^TP\mathbf w\\
>&=\mathbf w^T\mathbf w\\
>&=\|\mathbf w\|^2.
>\end{aligned}
>$$
>
>즉,
>
>$$
>\boxed{\sum_{i=1}^nx_i^2 = \sum_{i=1}^nw_i^2}
>$$
>
>결론: 
>
>$$
>\boxed{
>\begin{aligned}
>A=A^T
>&\Rightarrow
>\text{정규직교 고유기저 }
>\mathbf p_1,\ldots,\mathbf p_n\text{ 존재}\\
>&\Rightarrow
>P=[\mathbf p_1:\cdots:\mathbf p_n]\text{는 직교행렬}\\
>&\Rightarrow
>P^TAP=\Lambda\\
>&\Rightarrow
>\mathbf x=P\mathbf w,\quad \mathbf w=P^T\mathbf x\\
>&\Rightarrow
>\mathbf x^TA\mathbf x
>=
>\sum_{i=1}^n\lambda_iw_i^2.
>\end{aligned}
>}
>$$

## 5.6. 스펙트럼 정리 (Spectral theorem)

### 특수 복소행렬의 정의와 유니터리 대각화

| 종류 | 정의 | 실수 행렬에서의 대응 |
|---|---|---|
| 에르미트행렬 (Hermitian) | $A^*=A$ | 대칭행렬 |
| 반에르미트행렬 (skew-Hermitian) | $A^*=-A$ | 반대칭행렬 |
| 유니터리행렬 (unitary) | $U^*U=UU^*=I$ | 직교행렬 |
| 정규행렬 (normal) | $A^*A=AA^*$ | 실수 정규행렬 |

**정리.** 복소 정사각행렬 $U=[u_1\ \cdots\ u_n]$에 대해 다음은 동치다.

1. $U^*U=I$이다.
2. $UU^*=I$이다.
3. $U$는 가역이고 $U^{-1}=U^*$이다.
4. 열벡터 $u_1,\ldots,u_n$이 정규직교기저를 이룬다.
5. 모든 $x,y\in\mathbb C^n$에 대해 $\langle Ux,Uy\rangle=\langle x,y\rangle$이다.

**증명.** $U^*U=I$이면 $Ux=0$에서 $x=U^*Ux=0$이므로 $U$는 단사이며 정사각이므로 가역이다. 따라서 $U^*=U^{-1}$이고 $UU^*=I$이다. 반대 방향도 같은 방법으로 얻는다. $(U^*U)_{ij}=u_i^*u_j$이므로 (1)과 (4)가 동치다. (1)에서 $\langle Ux,Uy\rangle=x^*U^*Uy=x^*y$를 얻으며, (5)에 $x=e_i,y=e_j$를 대입하면 (1)이 성립한다. $\square$

따라서 유니터리 여부는 역행렬을 별도로 계산하지 않고 $U^*U=I$ 또는 각 열의 정규직교성을 확인하여 판정할 수 있다. 유니터리행렬은 내적과 노름을 보존하며 $|\det U|=1$이다. 에르미트 및 반에르미트행렬은 $A^*A=AA^*$를 직접 만족하며, 유니터리행렬은 양쪽 곱 모두 $I$이므로 정규행렬이다. 역으로 일반 정규행렬이 에르미트 또는 유니터리일 필요는 없다. 예를 들어 $A=\operatorname{diag}(2,i)$는 정규이지만 어느 쪽도 아니다.

**정의 (유니터리 대각화).** 정사각행렬 $A$에 대해 유니터리행렬 $U$와 대각행렬 $D$가 존재하여

$$U^*AU=D\quad\Longleftrightarrow\quad A=UDU^*$$

가 성립하면 $A$가 유니터리 대각화 가능 (unitarily diagonalizable)하다고 한다. 이 정의에서 정규성은 미리 가정하지 않는다. 정규성과 유니터리 대각화 가능성이 동치라는 것이 다음 정리의 내용이다. $U^*=U^{-1}$이므로 닮음변환의 특수한 경우이며, 5.2절의 닮음 불변량들이 유지된다. 일반 닮음 대각화 $P^{-1}AP=D$에서 $P$는 정규직교행렬일 필요가 없다는 점이 다르다.

### 복소 스펙트럼 정리와 증명

**정리.** 복소 정사각행렬 $A$가 정규행렬일 필요충분조건은 유니터리행렬 $U$와 대각행렬 $D$에 대해 $A=UDU^*$인 것이다.

**증명.** 충분성은 $DD^*=D^*D$로부터 따른다. 필요성을 보인다. $A$가 정규이면 $B=A-\lambda I$도 정규이고, $\|Bx\|=\|B^*x\|$이므로 $\ker B=\ker B^*$이다. 복소수에서 단위 고유벡터 $u$를 택하면 $Au=\lambda u$, $A^*u=\bar\lambda u$이다. $x\perp u$이면 $\langle u,Ax\rangle=\langle A^*u,x\rangle=0$이고 같은 방식으로 $A^*x\perp u$이다. 따라서 $u^\perp$는 $A,A^*$ 모두에 대해 불변이고 제한 사상도 정규다. 차원에 대한 귀납으로 정규직교 고유기저를 얻는다. $\square$

**따름정리.** 에르미트행렬의 고윳값은 실수다. $u^*Au=\lambda\|u\|^2$와 $u^*Au=\overline{u^*Au}$를 이용한다. 실수 대칭행렬에서는 복소 고유벡터의 실수부 또는 허수부 중 영이 아닌 것을 실수 고유벡터로 택한 뒤 같은 귀납을 적용하여 실수 직교행렬 $Q$로 $A=QDQ^T$를 얻는다.

실수 정규행렬이라고 모두 실수 직교 대각화되는 것은 아니다. 90도 회전행렬은 정규이지만 실수 대각화되지 않는다. 정규행렬의 서로 다른 고유공간들은 서로 직교한다.

스펙트럼 분해는 $A=\sum_i\lambda_iq_iq_i^*$로 나타낸다. 중복 고윳값을 묶으면 고유공간으로의 정사영 $P_\lambda$를 이용해 $A=\sum_\lambda\lambda P_\lambda$가 된다.

**예제.** $A=\begin{pmatrix}2&i\\-i&2\end{pmatrix}$는 에르미트행렬이다. $\chi_A(t)=(t-2)^2-1$이므로 고윳값은 3, 1이다. 각각의 단위 고유벡터는 $q_1=(i,1)^T/\sqrt2$, $q_2=(-i,1)^T/\sqrt2$이며 $q_1^*q_2=0$이다. 따라서 $Q=[q_1\ q_2]$라 하면 $Q^*AQ=\operatorname{diag}(3,1)$이다.

### 대칭·에르미트·직교·정규의 관계

에르미트 $A^*=A$, 반에르미트 $A^*=-A$, 유니터리 $A^*A=AA^*=I$는 모두 정규행렬이다. 실수에서는 각각 대칭, 반대칭, 직교를 포함한다. 반에르미트행렬의 고윳값은 순허수 또는 0이다. $Av=\lambda v$이면 $v^*Av=\lambda\|v\|^2$이고 그 켤레는 $-v^*Av$이므로 $\bar\lambda=-\lambda$이다. 유니터리행렬의 고윳값은 단위원에 놓인다. 실수 직교행렬의 실수 고윳값만 $\pm1$이고 복소 고윳값은 그 외에도 가능하다.

정규행렬의 유니터리 대각화와 정규직교 고유기저의 존재는 같은 말이다. 실수 대칭행렬에 대해서는 서로 다른 고윳값에 대응하는 벡터의 직교성을 직접 증명할 수 있다. $Av=\lambda v,Aw=\mu w$이면 $w^TAv=\lambda w^Tv$, 또한 $w^TAv=(Aw)^Tv=\mu w^Tv$이므로 $(\lambda-\mu)w^Tv=0$이다. 서로 다른 고윳값이라면 내적은 0이다. 중복 고윳값의 고유공간 내부에서는 Gram–Schmidt를 적용해 직교기저를 선택한다. 고유공간은 부분공간이므로 정규직교화된 벡터도 같은 고윳값의 고유벡터다.

**복소 정규행렬의 고유벡터 직교성에 관한 직접 증명.** $Av=\lambda v$, $Aw=\mu w$이고 $\lambda\ne\mu$라 하자. 정규성에 의해 $A^*v=\bar\lambda v$이다. 따라서

$$\mu\langle v,w\rangle=\langle v,Aw\rangle=\langle A^*v,w\rangle=\lambda\langle v,w\rangle.$$

그러므로 $(\mu-\lambda)\langle v,w\rangle=0$이고 $\langle v,w\rangle=0$이다. 이 증명에서 첫 인수의 켤레선형성을 적용하여 $\langle \bar\lambda v,w\rangle=\lambda\langle v,w\rangle$가 된다는 점에 주의한다. $\square$

### 유니터리 대각화의 일반적인 계산 절차

1. $A^*A=AA^*$인지 확인하여 정규성을 판정한다. 에르미트행렬이라면 $A=A^*$인지만 확인해도 충분하다.
2. 특성방정식을 풀어 고윳값들의 대수적 중복도를 구한다.
3. 각 고유공간 $\ker(A-\lambda I)$의 기저를 구한다.
4. 중복 고윳값에 대응하는 고유공간 내부에서 Gram–Schmidt를 적용하고 각 벡터의 노름을 1로 만든다. 서로 다른 고유공간은 이미 직교하므로 별도의 직교화가 필요하지 않다.
5. 정규직교화된 고유벡터들을 열로 배치해 $U$를 만들고 동일한 순서로 고윳값을 배치한 대각행렬 $D$를 구성한다.
6. $U^*U=I$와 $AU=UD$를 검증하면 $U^*AU=D$가 성립한다.

중복 고윳값이 있는 경우에도 정규행렬의 스펙트럼 정리가 각 고유공간의 기하적 중복도와 대수적 중복도가 같음을 보장한다. 대각화 행렬 자체는 고유벡터의 위상, 순서, 중복 고유공간에서의 기저 선택에 따라 달라질 수 있다.

### 대칭행렬의 직교 대각화 계산

$A=\begin{pmatrix}4&2\\2&4\end{pmatrix}$를 예로 들면 $\det(\lambda I-A)=(\lambda-4)^2-4=(\lambda-6)(\lambda-2)$이다. $\lambda=6$에서는 $-2x+2y=0$, $\lambda=2$에서는 $2x+2y=0$을 얻는다. 정규화한 고유벡터는 $q_1=(1,1)^T/\sqrt2$, $q_2=(1,-1)^T/\sqrt2$이다. $Q=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$는 $Q^TQ=I$이고 $Q^TAQ=\begin{pmatrix}6&0\\0&2\end{pmatrix}$이다. 스펙트럼 분해를 직접 전개하면 $A=6q_1q_1^T+2q_2q_2^T$이다.

원본의 대칭행렬 $A_0=\begin{pmatrix}1&2\\2&1\end{pmatrix}$는 위 예제에서 $3I$를 뺀 행렬이다. 따라서 동일한 $Q$로 대각화되며 고윳값은 $3,-1$이다. 검증하면

$$Q\operatorname{diag}(3,-1)Q^T=\tfrac12\begin{pmatrix}1&1\\1&-1\end{pmatrix}\begin{pmatrix}3&0\\0&-1\end{pmatrix}\begin{pmatrix}1&1\\1&-1\end{pmatrix}=\begin{pmatrix}1&2\\2&1\end{pmatrix}.$$

고윳값에 양수와 음수가 모두 있으므로 $A_0$는 부정치이고 행렬식은 $-3$이다. $A_0^k=Q\operatorname{diag}(3^k,(-1)^k)Q^T$이다. 양정치 행렬에서는 로그나 분수 거듭제곱 등도 대각원소에 해당 스칼라 함수를 적용하여 정의할 수 있다 (6.2절).

### 복소 에르미트행렬의 유니터리 대각화 예제 (06 원본)

$A=\begin{pmatrix}1&1+i\\1-i&0\end{pmatrix}$는 $A^*=A$이다. 특성다항식은 $\det(tI-A)=(t-1)t-(1+i)(1-i)=t^2-t-2=(t-2)(t+1)$이다.

**1단계: 고유공간의 기저 계산.** 고윳값 $2$의 경우

$$A-2I=\begin{pmatrix}-1&1+i\\1-i&-2\end{pmatrix}\sim\begin{pmatrix}1&-(1+i)\\0&0\end{pmatrix}.$$

$(A-2I)v=0$에서 $x=(1+i)y$를 얻으므로 $E_2=\operatorname{span}\{(1+i,1)^T\}$이다. 고윳값 $-1$의 경우

$$A+I=\begin{pmatrix}2&1+i\\1-i&1\end{pmatrix}\sim\begin{pmatrix}1&(1+i)/2\\0&0\end{pmatrix}.$$

따라서 $x=-(1+i)y/2$이고 $E_{-1}=\operatorname{span}\{(-1-i,2)^T\}$이다. 두 고유공간의 차원이 각각 1이므로 기저벡터를 $v_2=(1+i,1)^T$, $v_{-1}=(-1-i,2)^T$로 택한다.

**2단계: 정규직교기저의 구성.** 두 벡터의 내적은 $(1-i)(-1-i)+2=-2+2=0$이다. 각 노름을 계산하면

$$\|v_2\|^2=(1-i)(1+i)+1=3,\quad \|v_{-1}\|^2=(-1+i)(-1-i)+4=6.$$

따라서 $u_2=v_2/\sqrt3$, $u_{-1}=v_{-1}/\sqrt6$은 정규직교기저다.

**3단계: 유니터리행렬과 대각행렬의 구성.**

$$P=\begin{pmatrix}(1+i)/\sqrt3&(-1-i)/\sqrt6\\1/\sqrt3&2/\sqrt6\end{pmatrix},\quad D=\begin{pmatrix}2&0\\0&-1\end{pmatrix}.$$

$P^*P=I$와 $AP=PD$를 확인하면 $P^*AP=D$이다. 구체적으로 $P^*P$의 대각성분은 각 고유벡터의 노름 제곱인 1이고 비대각성분은 서로 다른 고유벡터의 내적인 0이다. $AP=[2u_2\ -u_{-1}]=PD$이므로 $P^*AP=P^*PD=D$이다. 허수부가 있는 행렬을 실수 대칭행렬과 동일하게 전치만 사용하면 직교조건을 정확하게 검증할 수 없으므로 켤레전치를 사용한다.

### 이차형식의 좌표변환

대칭행렬의 경우 모든 벡터에 공통으로 사용할 수 있는 직교행렬 $Q$가 존재하고 $A=Q\Lambda Q^T$이다. 임의의 $x$에 대해 $w=Q^Tx$로 두면 $x=Qw$이고 $x=\sum_i w_iq_i$이다. 각 $q_i$와 내적을 취하면 $w_i=q_i^Tx$이다. 따라서

$$x^TAx=(Qw)^TA(Qw)=w^T\Lambda w=\sum_{i=1}^n\lambda_iw_i^2,\qquad\|x\|^2=\|w\|^2.$$

이 변환에서 달라지는 것은 좌표계이고, 이차형식의 값은 보존된다. 원래 좌표에서 교차항이 존재할 수 있으나 고유벡터를 축으로 하는 좌표계에서는 교차항이 제거된다. 따라서 고윳값의 부호로 양정치성, 극값, 타원의 주축을 분석할 수 있다.

## 5.7. 고윳값과 행렬 연산의 관계

복소수에서 중복도를 포함한 고윳값이 $\lambda_i$이면 $\operatorname{tr}A=\sum_i\lambda_i$, $\det A=\prod_i\lambda_i$이다. Jordan 표준형 또는 특성다항식 계수를 이용한다. 일반 행렬에서 계수가 영이 아닌 고윳값 개수와 같다는 명제는 거짓이다. 예를 들어 $\begin{pmatrix}0&1\\0&0\end{pmatrix}$는 고윳값이 모두 0이지만 계수가 1이다. 대각화 가능 행렬에서는 성립한다.

멱등행렬은 최소다항식이 $t(t-1)$을 나누므로 대각화 가능하며 고윳값은 0 또는 1이다. 따라서 $\operatorname{tr}P=r(P)$이며 어떤 가역 $S$에 대해 $S^{-1}PS=I_r\oplus0$이다. 정사영이면 $S$를 유니터리로 선택할 수 있다. 유니터리행렬의 고윳값은 $|\lambda|=1$이다. 이는 $\|Av\|=\|v\|$를 이용한다.

직합의 특성다항식은 각 행렬의 특성다항식의 곱이다. Kronecker 곱의 고윳값은 중복도를 포함하여 모든 $\lambda_i\mu_j$이다. 복소수에서 두 행렬을 각각 Jordan 표준형으로 삼각화하면 그 Kronecker 곱도 삼각이고 대각원소가 해당 곱이라는 점으로 증명할 수 있다.

$A\in F^{m\times n}$, $B\in F^{n\times m}$에 대해 $\det(I_m+tAB)=\det(I_n+tBA)$이다 (3.5절). 따라서 $AB,BA$는 0이 아닌 고윳값을 대수적 중복도까지 공유한다. 크기가 다르면 0의 중복도는 다를 수 있다.

### 고윳값 합과 곱의 특성다항식 증명

$\chi_A(t)=\prod_{i=1}^n(t-\lambda_i)$에서 $t^{n-1}$의 계수는 $-\sum_i\lambda_i$이고 상수항은 $(-1)^n\prod_i\lambda_i$이다. 반면 Leibniz 전개에서 $t^{n-1}$항을 얻으려면 대각항 중 하나를 $-a_{ii}$로 선택하고 나머지를 $t$로 선택해야 하므로 계수는 $-\sum_i a_{ii}$이다. 상수항은 $\det(-A)=(-1)^n\det A$이다. 비교하여 대각합과 행렬식 공식이 성립한다. 가역이면 $\operatorname{tr}(A^{-1})=\sum_i\lambda_i^{-1}$이다. 대칭 실수행렬의 경우 $\operatorname{tr}(A^TA)=\sum_i\lambda_i^2$이며, 정규 복소행렬에서는 $\sum_i|\lambda_i|^2$이다. 비정규행렬에서는 일반적으로 특잇값 제곱의 합이지 고윳값 절댓값 제곱의 합이 아니다.

### 일반 멱등행렬의 표준형과 계수

$P^2=P$, $r(P)=k$이면 $F^n=\operatorname{im}P\oplus\ker P$이다. 상에서 $P$는 항등, 핵에서 영사상이다. 상의 기저 $p_1,\ldots,p_k$와 핵의 기저 $p_{k+1},\ldots,p_n$을 이어 붙인 가역행렬 $S$에 대해 $PS=SE_k$, $E_k=\operatorname{diag}(I_k,0)$이다. 따라서 $S^{-1}PS=E_k$이다. 대각합의 닮음 불변성으로 $\operatorname{tr}P=k=r(P)$이다. 1의 대수적 중복도는 $k$, 0의 중복도는 $n-k$이다. 이 증명은 고윳값이 0과 1이라는 사실만으로 대각화 가능성을 가정하지 않는다.

$P$가 자기수반이면 상과 핵이 직교하고 그 각각의 정규직교기저를 결합해 $S$를 유니터리로 선택할 수 있다. 반대로 $P=SE_kS^*$이고 $S$가 유니터리이면 $P^*=P$, $P^2=P$이다. 따라서 이는 정사영의 표준형이다 (4장). 위의 결과는 최소다항식이 $t(t-1)$을 나눈다는 사실로도 얻는다.

### Kronecker 곱과 직합의 고유벡터

$Av=\lambda v,Bw=\mu w$이면 $(A\otimes B)(v\otimes w)=Av\otimes Bw=\lambda\mu(v\otimes w)$이다. $v,w\ne0$이면 적어도 하나의 성분곱이 영이 아니므로 $v\otimes w\ne0$이다. 대각화 가능한 경우에는 이 텐서 고유벡터들이 전체 기저를 이룬다.

직합 $A\oplus B$의 고윳값은 두 스펙트럼의 합집합(중복도를 포함한 합)이며 $\lambda+\mu$가 아니다. $\binom v0$에는 $\lambda$, $\binom 0w$에는 $\mu$가 대응한다. $\binom vw$는 $\lambda=\mu$일 때에만 그 공통 고윳값의 고유벡터다. $A\otimes I+I\otimes B$라는 **Kronecker 합**에서야 $v\otimes w$의 고윳값이 $\lambda+\mu$가 된다.

### AB와 BA의 특성다항식 및 중복도

$A:m\times n,B:n\times m$, $n\ge m$라 하자. $t\ne0$에서 행렬식 보조정리를 적용하면

$$\det(tI_n-BA)=t^n\det(I_n-t^{-1}BA)=t^n\det(I_m-t^{-1}AB)=t^{n-m}\det(tI_m-AB).$$

양변은 다항식이므로 $t=0$에서도 성립한다. 따라서 $n-m$만큼 추가적인 영 고윳값의 대수적 중복도가 존재한다. 부호가 $(-t)^{n-m}$가 아님에 주의한다. $ABv=\lambda v,\lambda\ne0$이면 $Bv\ne0$이고 $(BA)(Bv)=\lambda(Bv)$이다. 역으로 $BAw=\lambda w$이면 $Aw\ne0$이고 $AB(Aw)=\lambda Aw$이다. 이는 대응 고유벡터를 구성하는 방법이다. 고윳값의 중복도까지 같다는 결과는 앞선 특성다항식 항등식에서 얻는다.

## 5.8. 동시 대각화

**정리.** 실수 대칭행렬 두 개가 동일한 직교행렬로 동시에 대각화될 필요충분조건은 $AB=BA$이다.

**증명.** 동시에 대각화되면 대각행렬의 곱은 교환한다. 역으로 $Av=\lambda v$이면 $A(Bv)=B(Av)=\lambda Bv$이므로 $A$의 각 고유공간은 $B$ 아래 불변이다. 각 공간에서 제한된 $B$를 정규직교 대각화하고 기저들을 합치면 된다. $\square$

이는 합동 (congruence) 대각화 $P^*AP$와 구별한다. $A\succ0$, $B=B^*$이면 $A^{-1/2}BA^{-1/2}=QDQ^*$에 대해 $P=A^{-1/2}Q$로 두어 $P^*AP=I$, $P^*BP=D$를 얻는다. $D$의 대각은 일반화 고윳값 $Bv=\lambda Av$다.

두 양반정치행렬 $A,B$도 합동으로 동시에 대각화할 수 있다. $S=A+B$의 핵은 $\ker A\cap\ker B$이며, 그 직교여공간에서 $S$는 양정치다. 해당 공간에서 $S^{-1/2}AS^{-1/2}$를 대각화하면 $S^{-1/2}BS^{-1/2}=I-S^{-1/2}AS^{-1/2}$도 대각화된다. 공통 핵의 기저를 추가하면 전체 공간에서 성립한다.

### 동시 대각화의 구분과 일반화 고유벡터

두 대칭행렬이 반드시 같은 직교행렬로 대각화되는 것은 아니다. $A=\operatorname{diag}(1,2)$, $B=\begin{pmatrix}2&1\\1&2\end{pmatrix}$이면 $AB\ne BA$여서 동시 직교 대각화가 불가능하다. 그러나 $A\succ0$이므로 합동으로는 가능하다. $C=A^{-1/2}BA^{-1/2}$는 대칭이고 $Cq=\lambda q$이면 $v=A^{-1/2}q$에 대해 $Bv=\lambda Av$이다. 일반화 고유벡터들을 열로 갖는 $P$는 $P^*AP=I$를 만족하므로 $A$가 정의하는 가중 내적에서는 정규직교이지만 표준 내적에서는 일반적으로 그렇지 않다.

공통 핵이 존재하는 두 PSD의 합동 대각화에서는 $S=A+B$가 전체 공간에서 가역이 아닐 수 있다. $x^*Sx=0$이면 $x^*Ax=x^*Bx=0$이고 PSD의 제곱근을 이용하면 $Ax=Bx=0$이다. 따라서 $\ker S=\ker A\cap\ker B$이다. 이에 직교하는 공간에서 $S$는 PD이고, $C=S^{-1/2}AS^{-1/2}$의 고윳값은 $[0,1]$에 속한다. 고유기저에서 $C$와 $I-C$가 동시에 대각화된다. 공통 핵에는 두 행렬 모두 영으로 작용하므로 해당 기저를 추가한다. 이 방법은 공통 핵을 무시하고 특이행렬 역을 계산하는 오류를 피한다.

### 정리 1 (동시 대각화의 필요충분조건)
같은 차수의 대칭행렬 $A, B$에 대하여, 직교행렬 $P$가 존재하여 $P^TAP$와 $P^TBP$가 모두 대각행렬이 될 필요충분조건은

$$AB = BA$$

이다.

**설명:**
- 두 대칭행렬이 교환가능(commute)하면 공통의 고유벡터 집합을 가진다.
- 이 공통 고유벡터들로 구성된 직교행렬 $P$가 두 행렬을 동시에 대각화한다.

### 정리 2 (양정치행렬을 이용한 동시 대각화)
같은 차수의 대칭행렬 $A, B$에서 $A$가 양정치행렬이면, 다음을 만족하는 정칙행렬 $P$가 존재한다:
- $P^TAP = I$
- $P^TBP = D$ (대각행렬)

여기서 $D$의 대각원소들은 $|B - \lambda A| = 0$에 대한 $\lambda$의 해들이다.

**설명:**
- 이는 일반화 고유치 문제(generalized eigenvalue problem) $B\mathbf{v} = \lambda A\mathbf{v}$의 해를 구하는 것과 관련된다.
- $A$가 양정치이므로 촐레스키 분해 등을 이용하여 $P$를 구성할 수 있다.

**참고) 이차형식과 대칭행렬의 관계**  
임의의 이차형식은 항상 대칭행렬로 나타낼 수 있다.  
일반적인 행렬 $B$에 대해 $x^TBx$가 주어졌을 때, 이를 대칭행렬로 변환할 수 있다:

$$x^TBx = x^T\left(\frac{B + B^T}{2}\right)x$$

**증명**:  
$x^TBx$는 스칼라이므로 전치해도 같다: $x^TBx = (x^TBx)^T = x^TB^Tx$  
따라서:

$$x^TBx = \frac{1}{2}(x^TBx + x^TB^Tx) = \frac{1}{2}x^T(B + B^T)x = x^T\left(\frac{B + B^T}{2}\right)x$$

여기서 $A = \frac{B + B^T}{2}$는 대칭행렬이다: $A^T = \left(\frac{B + B^T}{2}\right)^T = \frac{B^T + B}{2} = A$  
따라서 모든 이차형식은 대칭행렬을 이용해 표현할 수 있으며, 이차형식을 다룰 때는 항상 대칭행렬을 사용하는 것이 표준이다.

### 정리 3 (비음정치행렬의 동시 대각화)
같은 차수의 대칭행렬 $A, B$가 모두 실행렬인 비음정치행렬일 때, $P^TAP$와 $P^TBP$가 모두 대각행렬이 되게 하는 정칙행렬 $P$가 존재한다.

**설명:**
- 두 비음정치행렬이 동시에 대각화 가능하다.
- 이는 주성분 분석(PCA)과 정준상관분석(CCA) 등에서 활용된다.


---

## ???

$A\in\mathbb R^{n\times n}$가 rank $k$인 대칭 멱등행렬이라고 하자. 그러면 어떤 직교행렬 $P$가 존재하여 $P^TAP=E_k$ 를 만족한다. 여기서

$$
E_k=
\begin{pmatrix}
I_k&0\\
0&0
\end{pmatrix}
=
\text{diag} (\underbrace{1,\ldots,1}_{k}, \underbrace{0,\ldots,0}_{n-k})
$$

동치:

$$
\boxed{A=PE_kP^T}
$$

**증명** 

1. 상공간에서 $A$는 항등변환이다

$\mathbf u\in\text{Col}(A)$라고 하자. 그러면 어떤 $\mathbf x$가 존재하여 $\mathbf u=A\mathbf x$ 이고, $A\mathbf u =A(A\mathbf x) =A^2\mathbf x =A\mathbf x =\mathbf u.$

따라서 $\mathbf u\in\text{Col}(A) \Rightarrow A\mathbf u=\mathbf u$  
즉, $\text{Col}(A)$의 모든 영이 아닌 벡터는 고윳값 $1$에 대응하는 고유벡터다.

2. 영공간에서 $A$는 영변환이다

$\mathbf v\in\text{Null}(A)$이면 영공간의 정의에 의해 $A\mathbf v=0.$.  
따라서 $\text{Null}(A)$의 모든 영이 아닌 벡터는 고윳값 $0$에 대응하는 고유벡터다.

3. 상공간과 영공간은 서로 직교한다

$\mathbf u\in\text{Col}(A)$이고 $\mathbf v\in\text{Null}(A)$라고 하자. $\mathbf u\in\text{Col}(A)$이므로 어떤 $\mathbf x$가 존재하여 $\mathbf u=A\mathbf x$ 이다. 그러면

$$
\begin{aligned}
\mathbf u^T\mathbf v
&=(A\mathbf x)^T\mathbf v\\
&=\mathbf x^TA^T\mathbf v\\
&=\mathbf x^TA\mathbf v\\
&=\mathbf x^T0\\
&=0.
\end{aligned}
$$

따라서 $\text{Col}(A)\perp \text{Null}(A)$ 이다. 또한 rank-nullity 정리에 의해 $\dim\text{Col}(A)=r(A)=k$ 이고 $\dim\text{Null}(A)=n-k$ 이다. 따라서

$$
\boxed{
\mathbb R^n
=\text{Col}(A) 
\mathbin{\overset{\perp}{\oplus}}
\text{Null}(A)
}
$$

4. 정규직교기저를 선택한다

$\text{Col}(A)$에서 정규직교기저 $\mathbf p_1,\ldots,\mathbf p_k$ 를 선택하고, $\text{Null}(A)$에서 정규직교기저 $\mathbf p_{k+1},\ldots,\mathbf p_n$ 을 선택한다.

두 공간이 서로 직교하므로 전체 벡터들 $\mathbf p_1,\ldots,\mathbf p_n$ 은 $\mathbb R^n$의 정규직교기저를 이룬다. 이들을 열벡터로 갖는 행렬을 $P= [\mathbf p_1:\cdots:\mathbf p_k: \mathbf p_{k+1}:\cdots:\mathbf p_n]$ 이라고 하자.

열벡터들이 정규직교하므로 $P^TP=PP^T=I.$ 따라서 $P$는 직교행렬이다.

5. $AP=PE_k$임을 보인다

$i=1,\ldots,k$에 대해 $\mathbf p_i\in\text{Col}(A)$이므로 $A\mathbf p_i=\mathbf p_i.$  
$i=k+1,\ldots,n$에 대해서는 $\mathbf p_i\in\text{Null}(A)$이므로 $A\mathbf p_i=0.$

따라서

$$
\begin{aligned}
AP
&=
[A\mathbf p_1:\cdots:A\mathbf p_k:
A\mathbf p_{k+1}:\cdots:A\mathbf p_n]\\
&=
[\mathbf p_1:\cdots:\mathbf p_k:
0:\cdots:0].
\end{aligned}
$$

한편 $PE_k = [\mathbf p_1:\cdots:\mathbf p_k: 0:\cdots:0]$ 이므로 $AP=PE_k.$

양변 왼쪽에 $P^T$를 곱하면 $P^TAP=P^TPE_k=E_k.$

따라서 $P^TAP=E_k$ 가 증명된다.

---

**스펙트럴 정리를 이용한 짧은 증명**

$A$가 실수 대칭행렬이므로 스펙트럴 정리에 의해 어떤 직교행렬 $P$가 존재하여 $P^TAP = \text{diag}(\lambda_1,\ldots,\lambda_n)$ 이다.

$\lambda$가 $A$의 고윳값이고 $\mathbf v\neq0$가 대응하는 고유벡터라면 $A\mathbf v=\lambda\mathbf v.$

따라서

$$
A^2\mathbf v
= A(\lambda\mathbf v)
= \lambda A\mathbf v
= \lambda^2\mathbf v.
$$

그런데 $A^2=A$이므로 $A^2\mathbf v=A\mathbf v=\lambda\mathbf v.$ 따라서 $\lambda^2\mathbf v=\lambda\mathbf v.$

$\mathbf v\neq0$이므로 $\lambda^2=\lambda$ 이고, $\lambda(\lambda-1)=0.$ 따라서 모든 고윳값은 $\lambda\in\{0,1\}$ 이다.

$A$는 대칭행렬이므로 0이 아닌 고윳값의 개수는 중복도를 포함하여 $r(A)$와 같다. $r(A)=k$이므로 고윳값 1이 정확히 $k$개이고, 고윳값 0이 $n-k$개다.

고유벡터의 순서를 적절히 배열하면

$$
P^TAP
=
\text{diag}
(\underbrace{1,\ldots,1}_{k},
\underbrace{0,\ldots,0}_{n-k})
=
E_k.
$$

따라서 명제가 증명된다.

### 일반 멱등행렬에 대해 성립하는 올바른 결과
위 정리와 유사하지만, 조건이 다르다.

$A$가 대칭이 아닐 수 있는 일반적인 멱등행렬이라면 직교행렬은 보장되지 않지만, 가역행렬을 이용한 대각화는 항상 가능하다.

즉,

$$
A^2=A,\qquad r(A)=k
\Rightarrow
\exists P\text{ 가역}:
P^{-1}AP=E_k
$$

**증명**

멱등행렬에서는 $\mathbb R^n  = \text{Col}(A)\oplus\text{Null}(A)$ 가 성립한다.

실제로 두 공간의 교집합에 속하는 벡터 $\mathbf z$를 생각하자. $\mathbf z\in\text{Col}(A) \cap \text{Null}(A).$  
$\mathbf z\in\text{Col}(A)$이므로 $A\mathbf z=\mathbf z$ 이고, 동시에 $\mathbf z\in\text{Null}(A)$이므로 $A\mathbf z=0.$  
따라서 $\mathbf z=0.$ 즉, $\text{Col}(A)\cap\text{Null}(A)=\{0\}.$

또한 $\dim\text{Col}(A)+\dim\text{Null}(A)=k+(n-k)=n$ 이므로

$$
\mathbb R^n = \text{Col}(A)\oplus\text{Null}(A)
$$

$\text{Col}(A)$의 기저를 $\mathbf p_1,\ldots,\mathbf p_k$ 로 선택하고, $\text{Null}(A)$의 기저를 $\mathbf p_{k+1},\ldots,\mathbf p_n$ 으로 선택한다.  
이들을 열벡터로 갖는 행렬 $P=[\mathbf p_1:\cdots:\mathbf p_n]$ 는 가역이다. 이전과 마찬가지로 $AP=PE_k$ 이므로

$$
\boxed{P^{-1}AP=E_k}
$$

다만 두 부분공간이 반드시 직교하지는 않으므로 $P$가 직교행렬이라고 보장할 수 없다.

### 다른 정리와의 관계

이 명제는 완전히 새로운 독립적인 정리라기보다 기존 정리들의 따름정리로 볼 수 있다.

**스펙트럴 정리와의 관계**

대칭 멱등행렬에 관한 명제는 다음 두 사실을 결합한 것이다.

$$
\begin{aligned}
A^T=A
&\Rightarrow
A\text{는 직교대각화 가능},\\
A^2=A
&\Rightarrow
A\text{의 고윳값은 }0\text{ 또는 }1.
\end{aligned}
$$

여기에 $r(A)=k$ 를 적용하면 고윳값 1이 정확히 $k$개라는 결론이 나온다.

따라서 대칭 멱등행렬 명제는 스펙트럴 정리의 특별한 경우다.

**일반 대각화 정리와의 관계**

멱등행렬의 최소다항식은 $m_A(t)\mid t(t-1)$ 을 만족한다.

다항식 $t(t-1)$은 서로 다른 일차인수만 가지므로 멱등행렬은 항상 대각화 가능하다. 따라서 일반 멱등행렬에 대해 $P^{-1}AP=E_k$ 가 성립한다.

즉, 일반 멱등행렬의 대각화 = 최소다항식에 의한 대각화 정리의 특별한 경우다.

**직교사영행렬의 정의와 관계**

실수행렬 $A$에 대해 다음 조건들은 서로 동치다.

$$
\boxed{
\begin{aligned}
&A\text{는 어떤 부분공간 위의 직교사영행렬}\\
\iff\;&A^2=A\text{이고 }A^T=A\\
\iff\;&\exists P\text{ 직교}:
P^TAP=E_k.
\end{aligned}
}
$$

따라서 수정된 명제는 직교사영행렬의 표준형을 나타내는 정리이기도 하다.

최종적으로 구분하면 다음과 같다.

| 조건                      | 결론                             |
| ----------------------- | ------------------------------ |
| $A^2=A$                 | 어떤 가역행렬 $P$에 대해 $P^{-1}AP=E_k$ |
| $A^2=A$, $A^T=A$        | 어떤 직교행렬 $P$에 대해 $P^TAP=E_k$    |
| $A^2=A$, $A^T\neq A$ 가능 | 직교대각화는 일반적으로 불가능               |
| $A^2=A$, $A^T=A$        | $A$는 직교사영행렬                    |

---

## 연습문제

1. $A$와 $A^T$의 고윳값이 같지만 고유공간이 다른 예를 찾아라.
2. $m_A(t)$가 일차인수 중복 없이 분해되면 대각화 가능함을 Lagrange 다항식을 이용해 증명하라.
3. 서로 교환하지 않는 대칭행렬 두 개가 합동으로는 동시에 대각화될 수 있는 예를 구성하라.

4. 다음 행렬 $A = \begin{pmatrix} 0 & -3 & -3 \\ 1 & 4 & 1 \\ -1 & -1 & 2 \end{pmatrix}$ 에 대해

(1) $A$를 대각화하는 행렬 $P$를 구하고, 대각행렬

$$B = P^{-1} A P$$

를 구하라.

(2) 두 행렬 $A, B$에 대하여 5.2절에 제시된 닮음 불변량을 확인하라.

5. 행렬
   $$
   M = \begin{pmatrix}
   0 & 1 & 0 \\
   0 & 0 & 1 \\
   1 & -3 & 3
   \end{pmatrix}
   $$
   에 대하여 행렬 $3M^5 - 5M^4$ 를 C-H 정리를 이용하여 구하라.

6. 세 복소벡터

   $$u=(1-i,4+2i,3)^T,\quad v=(2,3i,4-i)^T,\quad w=(2+i,-2i,4-5i)^T$$

   에 대해 $\overline{\langle u,w\rangle+\langle\|u\|v,u\rangle}$를 계산하라. 내적은 5.0.3절의 두 번째 인수 선형 규약을 사용한다.

7. 모든 $2 \times 2$ 실행렬 $A$의 대각성분의 총합을 $\text{tr}(A)$라 할 때,
   $\text{tr}(A)^2 -4\det(A) \lt 0$이면 A는 두개의 복소켤레 고윳값을 가짐을 증명하라.

8. 에르미트행렬
   $$
   A = \begin{pmatrix}
   2 & 1+i \\
   1-i & 3
   \end{pmatrix}  
   $$

   을 유니터리 대각화하라.

### 추가 증명 문제 (복소벡터공간)

1. 복소켤레사상이 실수선형이지만 복소선형은 아님을 증명하라.
2. 켤레전치의 곱셈 순서가 반전되는 이유를 성분별로 증명하라.
3. 정규행렬 $A$의 고유벡터 $v$가 $A^*$의 고유벡터이기도 함을 보이고, 대응 고윳값을 구하라.
4. 모든 에르미트행렬과 유니터리행렬은 정규행렬이나 정규행렬은 반드시 에르미트 또는 유니터리일 필요가 없음을 증명하라.

## 원본 내용 대응

- 본 장의 통합 범위: 기존 노트 01의 대칭행렬 대각화 및 행렬함수, 05의 고윳값·중복도·닮음·최소다항식·Jordan·동시 대각화·멱등행렬, 06의 복소 고윳값·유니터리 대각화. 반복된 정의는 하나로 정리하고 가정·계산·증명·반례·기존 연습문제는 주제에 맞게 재배치하였다.

| 06 원본의 주제 | 통합 위치 |
|---|---|
| 복소벡터공간의 정의, 실수부·허수부와 켤레 | 5.0.1–5.0.2절 |
| 복소내적의 정의, 공리 및 연산법칙 | 5.0.3절 |
| 켤레전치행렬의 정의와 성질 | 5.0.4절 |
| 복소 고윳값, 고유공간, 실수행렬의 켤레쌍 정리 | 5.1절 |
| 에르미트·유니터리·정규행렬, 유니터리 대각화 | 5.6절 |
| 에르미트행렬의 대각화 단계별 계산 예제 | 5.6절 |
| 복소내적 계산, 켤레 고윳값, 대각화 문제 | 기존 연습문제 2 |

## 참고문헌

- Axler, *Linear Algebra Done Right*, 4판, 5, 7–8장. [공개 교재](https://linear.axler.net/), [8장 Jordan form 및 generalized eigenvectors 강의](https://linear.axler.net/LADRvideos4e.html).
