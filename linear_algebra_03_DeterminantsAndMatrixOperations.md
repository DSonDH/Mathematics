# 3. 행렬식과 행렬 연산

> **공통 표기.** 유한차원 벡터공간, 체 $F=\mathbb R$ 또는 $\mathbb C$를 기본으로 한다. 벡터는 열벡터이며 $A^*=\overline A^T$이다. 실수에서는 $A^*=A^T$이다. 내적은 두 번째 인수에 선형인 $\langle u,v\rangle=u^*v$를 사용한다. $r(A)=\operatorname{rank}A$, $\operatorname{Col}(A)=\operatorname{im}A$로 쓴다.

## 전체 학습 순서

[1. 대수구조와 벡터공간](linear_algebra_01_VectorSpaces.md) · [2. 선형사상과 계수](linear_algebra_02_LinearMapsAndRank.md) · [3. 행렬식과 행렬 연산](linear_algebra_03_DeterminantsAndMatrixOperations.md) · [4. 내적과 정사영](linear_algebra_04_InnerProductsAndProjections.md) · [5. 고윳값과 대각화](linear_algebra_05_EigenvaluesAndSpectralTheory.md) · [6. 양정치성과 행렬분해](linear_algebra_06_DefinitenessAndFactorizations.md) · [7. 행렬미적분과 최적화](linear_algebra_07_MatrixCalculusAndOptimization.md) · [8. 통계학과 데이터 분석](linear_algebra_08_StatisticsAndDataAnalysis.md)

TODO: 개념 추가: Cauchy–Binet 정리

## 3.1. 행렬식 (Determinant)
FIXME:: 소행렬과 소행렬식의 기호 혼용

**정의.** $A\in F^{n\times n}$에 대해 순열군 $S_n$을 사용하여

$$\det A=\sum_{\sigma\in S_n}\operatorname{sgn}(\sigma)\prod_{i=1}^n a_{i,\sigma(i)}.$$

이는 각 열에 대해 선형이고 두 열을 교환하면 부호가 바뀌며 $\det I=1$인 유일한 함수다. 유일성은 각 열을 표준기저의 결합으로 전개하면 중복 열 항은 0이고 순열에 해당하는 항만 남는다는 사실에서 따른다.

**정리.** $\det(AB)=\det A\det B$이다.

**증명.** $B$의 열에 대해 $f(B)=\det(AB)$는 교대 다중선형이고 $f(I)=\det A$다. 위 유일성의 전개 논리를 적용하면 $f(B)=\det A\det B$이다. $\square$

| 성질 | 근거 |
|---|---|
| $\det A^T=\det A$ | 순열을 역순열로 치환 |
| $\det(cA)=c^n\det A$ | 각 열의 선형성 |
| 삼각행렬의 행렬식은 대각원소의 곱 | 순열 전개에서 항등순열 외의 항은 0 |
| 행 교환 시 부호 반전 | 교대성 |
| 한 행에 다른 행의 배수를 더해도 불변 | 다중선형성과 중복 행의 행렬식 0 |

행렬식은 행렬 전체에 대해 선형이 아니다. 예컨대 $A=B=I_2$이면 $\det(A+B)=4\ne2$이다.

**라플라스 전개.** $M_{ij}$를 $i$행과 $j$열을 삭제한 소행렬, $C_{ij}=(-1)^{i+j}\det M_{ij}$를 여인수라 하면 $\det A=\sum_j a_{ij}C_{ij}$이다. 순열을 $\sigma(i)=j$별로 묶으면 이 식을 얻는다. 열을 기준으로도 전개할 수 있다.

### 행렬식의 기하학적 의미와 저차 계산

행렬식은 행렬의 길이·크기가 아니라 정사각 선형변환의 부피 배율과 방향 반전을 나타낸다. 실수 행렬 $A$의 열벡터가 만드는 평행육면체의 부피는 $|\det A|$이고, 부호는 방향을 나타낸다. 열이 종속이면 부피가 0이다. 2차원에서 $A=\begin{pmatrix}2&1\\0&3\end{pmatrix}$이면 평행사변형의 넓이는 6이다.

**빈 행렬.** $0\times0$ 행렬의 행렬식은 빈 곱의 규약으로 1이다. 특히 $1\times1$ 행렬의 여인수 전개에 이 규약이 필요하다. $\det(a)=a$이고 $2\times2$에서는 $ad-bc$이다. $3\times3$에서는

$$\det A=a_{11}(a_{22}a_{33}-a_{23}a_{32})-a_{12}(a_{21}a_{33}-a_{23}a_{31})+a_{13}(a_{21}a_{32}-a_{22}a_{31}).$$

예를 들어 $A=\begin{pmatrix}1&2&3\\0&4&5\\1&0&6\end{pmatrix}$의 행렬식은 $1(24)-2(-5)+3(-4)=22$이다. $4\times4$에서는 첫 행을 기준으로 $a_{11}M_{11}-a_{12}M_{12}+a_{13}M_{13}-a_{14}M_{14}$이다. 여기서 $M_{ij}$는 삭제 후 얻은 행렬 자체가 아니라 그 행렬의 행렬식(소행렬식)이다. 어떤 행 또는 열로 전개해도 동일하다.

### 행연산을 이용한 곱의 행렬식 증명

기본행렬 $E$의 경우 행 교환, 비영 스칼라배, 다른 행의 배수 더하기에 대해 각각 $\det(EX)=(-1)\det X$, $c\det X$, $\det X$가 성립한다. 즉 행연산의 개별 성질만으로 $\det(EX)=\det E\det X$이다. $A$가 가역이면 소거법으로 $E_k\cdots E_1A=I$인 기본행렬들을 얻는다. 이를 $AB$에 차례대로 적용하면 $\det B=(\prod_i\det E_i)\det(AB)$이다. $A$에도 적용하면 $1=(\prod_i\det E_i)\det A$이므로 $\det(AB)=\det A\det B$이다. $A$가 특이하면 $r(AB)\le r(A)<n$이므로 양변 모두 0이다. 이 증명은 곱의 행렬식 성질을 가정한 순환논증을 피한다.

### 일반화 라플라스 전개

$I\subseteq\{1,\ldots,n\}$가 $k$개 인덱스를 가지면

$$\det A=\sum_{|J|=k}(-1)^{\sum I+\sum J}\det A[I,J]\det A[I^c,J^c].$$

증명은 Leibniz 순열 전개를 선택한 행 집합 $I$가 어떤 열 집합 $J$로 대응되는지에 따라 묶는다. 각 묶음에서 $I,J$를 앞쪽으로 이동시키는 순열 부호가 $(-1)^{\sum I+\sum J}$이고 내부 순열의 두 합이 각각 두 소행렬식이 된다. $k=1$이면 일반적인 여인수 전개다.

정사각 실수 행렬이 직교이면 $Q^TQ=I$에 의해 $(\det Q)^2=1$이다. 복소 유니터리행렬에서는 $\det Q^*\det Q=|\det Q|^2=1$이다. 멱등행렬 $P$에 대해서는 $(\det P)^2=\det P$이므로 0 또는 1이다. 가역 멱등행렬은 양변에 역을 곱하면 $P=I$이다. $\det(A^k)=(\det A)^k$이다.

## 3.2. 역행렬과 크래머 공식

**정리.** 정사각행렬 $A$에 대해 가역성, $r(A)=n$, $\ker A=\{0\}$, $\det A\ne0$은 동치다.

**증명.** 앞선 차원정리에 의해 최대계수는 전단사와 동치다. 가역이면 $\det(A)\det(A^{-1})=1$이다. 반대로 가역이 아니면 열이 종속이고 교대 다중선형성으로 행렬식이 0이다. $\square$

수반행렬 (adjugate) $\operatorname{adj}(A)=(C_{ji})$는 켤레전치 $A^*$와 다른 개념이다. 라플라스 전개로 $A\operatorname{adj}(A)=\operatorname{adj}(A)A=(\det A)I$를 얻는다. 특히 비대각 성분은 중복 행 또는 열의 행렬식이다. 따라서 가역일 때

$$A^{-1}=\frac{\operatorname{adj}(A)}{\det A},\qquad x_i=\frac{\det A_i(b)}{\det A}.$$

두 번째 식은 $Ax=b$에서 $i$열을 $b=\sum_j x_ja_j$로 바꾼 행렬식을 전개하면 중복 열 때문에 $x_i\det A$만 남는다는 점으로 증명한다. 계산에는 보통 여인수 전개나 크래머 공식보다 소거법을 사용한다.

**Vandermonde 행렬식.** $V_{ij}=t_i^{j-1}$이면 $\det V=\prod_{i<j}(t_j-t_i)$이다. 증명은 행렬식이 $t_j=t_i$에서 0이므로 각 차가 인수이며 총차수가 $n(n-1)/2$로 같다는 사실을 이용한다. $t_1^0t_2^1\cdots t_n^{n-1}$의 계수가 1이어서 비례상수는 1이다.

### 역행렬의 동치 조건과 계산

정사각행렬 $A\in F^{n\times n}$에 대해 다음 조건들은 모두 동치다: 역행렬이 존재한다, $\det A\ne0$, $r(A)=n$, $\ker A=\{0\}$, $Ax=0$의 해가 0뿐이다, 행과 열 각각이 독립이다, $Ax=b$가 모든 $b$에서 유일해를 갖는다, $x\mapsto Ax$가 전단사다, 0이 고윳값이 아니다, RREF가 $I_n$이다. 각 동치는 계수-널리티, 피벗 수, 행렬식의 특이성 및 고윳값 정의로 연결된다.

특이행렬은 어떤 영이 아닌 방향을 0으로 보내므로 정보가 소실되어 역변환이 불가능하다. 역행렬을 이용한 방정식 풀이는 계수가 정사각이고 가역일 때에만 사용한다. 직사각 행렬에서 왼쪽·오른쪽 역은 따로 존재할 수 있다. 예를 들어 $A=(1,0)$, $B=(1,0)^T$이면 $AB=I_1$이나 $BA\ne I_2$이다. 정사각행렬 $A,B$가 같은 크기일 때에는 $AB=I$이면 $\det A\det B=1$로 둘 다 가역이고 $B=A^{-1}$이므로 $BA=I$도 성립한다.

**2차 역행렬 공식.** $ad-bc\ne0$이면

$$\begin{pmatrix}a&b\\c&d\end{pmatrix}^{-1}=\frac1{ad-bc}\begin{pmatrix}d&-b\\-c&a\end{pmatrix}.$$

**계산 예제.** $A=\begin{pmatrix}2&1\\1&3\end{pmatrix}$의 행렬식은 5, 역행렬은 $\frac15\begin{pmatrix}3&-1\\-1&2\end{pmatrix}$이다. $A^{-1}$의 $(i,j)$ 성분은 $C_{ji}/\det A$이므로 여인수의 행·열 순서가 뒤바뀐다는 점에 주의한다. 가우스–조던 소거로도 $[A\mid I]\to[I\mid A^{-1}]$을 얻는다. 이는 왼쪽에 곱한 기본행렬들의 곱이 $A^{-1}$이라는 뜻이다.

**역행렬의 연산.** $(AB)^{-1}=B^{-1}A^{-1}$, $(A^*)^{-1}=(A^{-1})^*$, $(A^{-1})^{-1}=A$, $\det(A^{-1})=1/\det A$이다. 예컨대 $(AB)(B^{-1}A^{-1})=I$와 반대 곱을 검증하면 첫 공식이 증명된다.

**병렬합 항등식.** $A,B,A+B$가 가역이면

$$ (A^{-1}+B^{-1})^{-1}=A(A+B)^{-1}B=B(A+B)^{-1}A.$$

증명: $A^{-1}+B^{-1}=A^{-1}(A+B)B^{-1}=B^{-1}(A+B)A^{-1}$이므로 각각 역을 취한다. 인수 순서를 임의로 바꾸면 안 된다.

## 3.3. 대각합 (Trace)

정사각행렬의 대각합은 $\operatorname{tr}A=\sum_i a_{ii}$이다. 선형이며 $\operatorname{tr}(AB)=\operatorname{tr}(BA)$는 양변이 동일한 이중합 $\sum_{i,j}a_{ij}b_{ji}$이기 때문이다. $A,B$가 직사각행렬이어도 두 곱이 정사각이면 성립한다.

순환치환 $\operatorname{tr}(ABC)=\operatorname{tr}(BCA)$는 가능하지만 임의 순서의 치환은 일반적으로 불가능하다. $x^*Ay=\operatorname{tr}(Ayx^*)$로 스칼라를 대각합으로 표현할 수 있다. 닮음 아래 대각합이 불변이다.

### 대각합의 성분별 증명과 순서의 제한

$\operatorname{tr}(ABC)=\sum_i(ABC)_{ii}=\sum_{i,j,k}a_{ij}b_{jk}c_{ki}$이고 스칼라곱의 가환성과 유한합의 순서를 이용하면 $\sum_{j,k,i}b_{jk}c_{ki}a_{ij}=\operatorname{tr}(BCA)$이다. 같은 논리로 $\operatorname{tr}(CAB)$도 같다. 이때 곱의 크기가 호환되어야 한다.

$\operatorname{tr}(AB)=\operatorname{tr}(BA)$가 $AB=BA$를 의미하지 않는다. 또한 $\operatorname{tr}(ABC)$와 $\operatorname{tr}(ACB)$는 다를 수 있다. $A=E_{12},B=E_{21},C=E_{11}$로 놓으면 $ABC=E_{11}$인 반면 $ACB=0$이다.

스칼라 이차형식에 대해 $\operatorname{tr}(Axx^*)=\sum_{i,j}a_{ij}x_j\overline{x_i}=x^*Ax$이다. $\operatorname{tr}(A^*)=\overline{\operatorname{tr}A}$이고, 실수에서는 전치 아래 불변이다. 대각합은 고윳값의 합(5장)이므로 $\operatorname{tr}A/n$은 대수적 중복도를 포함한 고윳값의 평균이다. 일반적으로 계수와 같지 않으며, 계수와 대각합이 우연히 같아도 멱등행렬이라는 결론은 성립하지 않는다. 예를 들어 $A=\operatorname{diag}(3,-1)$은 계수와 대각합이 모두 2이지만 멱등이 아니다.

## 3.4. 블록행렬과 Schur 보완

$M=\begin{pmatrix}A&B\\C&D\end{pmatrix}$에서 각 블록의 크기가 호환되어야 한다. 전치에서는 블록의 위치와 각 블록 자체가 전치된다. 블록곱은 일반 행렬곱과 같은 순서를 지켜야 한다.

$A$가 가역이면 Schur 보완 $S=D-CA^{-1}B$를 정의한다.

$$M=\begin{pmatrix}I&0\\CA^{-1}&I\end{pmatrix}\begin{pmatrix}A&B\\0&S\end{pmatrix}.$$

따라서 $\det M=\det A\det S$이고 $M$의 가역성은 $S$의 가역성과 동치다. 두 인수를 역순으로 역행렬화하면

$$M^{-1}=\begin{pmatrix}A^{-1}+A^{-1}BS^{-1}CA^{-1}&-A^{-1}BS^{-1}\\-S^{-1}CA^{-1}&S^{-1}\end{pmatrix}.$$

$D$가 가역인 경우에는 $A-BD^{-1}C$가 대응하는 보완이다. 블록 대각·삼각행렬의 행렬식은 대각 블록들의 행렬식의 곱이다.

### 블록연산 전개와 두 Schur 보완 공식

블록들이 호환되는 경우

$$\begin{pmatrix}A&B\\C&D\end{pmatrix}\begin{pmatrix}E&F\\G&H\end{pmatrix}=\begin{pmatrix}AE+BG&AF+BH\\CE+DG&CF+DH\end{pmatrix}.$$

특히 블록 열벡터 $(E,G)^T$와 곱하면 $(AE+BG,CE+DG)^T$이다. 덧셈은 같은 위치의 블록끼리 수행하고, 전치는 $\begin{pmatrix}A^T&C^T\\B^T&D^T\end{pmatrix}$이다. 대각블록은 정사각형이어야 Schur 보완을 정의할 수 있지만 비대각블록은 일반적으로 직사각이다.

**블록 소거 증명.** $A$가 가역일 때

$$\begin{pmatrix}I&0\\-CA^{-1}&I\end{pmatrix}M\begin{pmatrix}I&-A^{-1}B\\0&I\end{pmatrix}=\begin{pmatrix}A&0\\0&S\end{pmatrix},\quad S=D-CA^{-1}B.$$

두 주변 인수는 블록 삼각행렬로 가역이고 행렬식이 1이다. 따라서 행렬식과 가역성 결과가 나온다. 역행렬은 $M^{-1}=\begin{pmatrix}I&-A^{-1}B\\0&I\end{pmatrix}\begin{pmatrix}A^{-1}&0\\0&S^{-1}\end{pmatrix}\begin{pmatrix}I&0\\-CA^{-1}&I\end{pmatrix}$이고 전개하면 본문의 공식이다.

**반대 순서.** $D$가 가역이고 $G=A-BD^{-1}C$도 가역이면

$$M^{-1}=\begin{pmatrix}G^{-1}&-G^{-1}BD^{-1}\\-D^{-1}CG^{-1}&D^{-1}+D^{-1}CG^{-1}BD^{-1}\end{pmatrix},\qquad \det M=\det D\det G.$$

이는 블록 행·열을 동시에 교환하여 위의 첫 공식을 적용하면 얻는다. $A,D$가 각각 가역일 필요는 없으며 선택한 피벗 블록과 그 Schur 보완이 가역이어야 한다. 특이 블록에 대해 일반화역행렬로 대체하는 일반화 Schur 보완은 추가 상공간 조건을 요구한다.

**연립방정식 관점.** $Ax+By=f, Cx+Dy=g$에서 $A$가 가역이면 $x=A^{-1}(f-By)$이고 $Sy=g-CA^{-1}f$이다. 즉 Schur 보완은 일부 변수를 소거한 뒤 남는 방정식의 계수행렬이다. 이 계산은 회귀분석의 분할 정규방정식과 조건부 공분산으로 이어진다.

## 3.5. 저계수 갱신 공식

$U,V\in F^{n\times k}$, $A\in F^{n\times n}$가 가역이라 하자.

$$\det(A+UV^*)=\det A\det(I_k+V^*A^{-1}U).$$

**증명.** $\begin{pmatrix}I&U\\-V^*&I\end{pmatrix}$의 두 Schur 보완을 계산하여 $\det(I+UV^*)=\det(I+V^*U)$를 얻은 뒤 $U$를 $A^{-1}U$로 바꾼다. $\square$

**Woodbury 항등식.** $K=I_k+V^*A^{-1}U$가 가역이면

$$ (A+UV^*)^{-1}=A^{-1}-A^{-1}UK^{-1}V^*A^{-1}.$$

**증명.** 오른쪽에 $A+UV^*$를 왼쪽에서 곱하면 추가 항이 $U[V^*A^{-1}-K K^{-1}V^*A^{-1}]=0$으로 상쇄된다. $\square$

$k=1$이면 행렬식 보조정리와 Sherman–Morrison 공식 $ (A+uv^*)^{-1}=A^{-1}-\frac{A^{-1}uv^*A^{-1}}{1+v^*A^{-1}u}$를 얻는다.

### 저계수 갱신의 조건 및 구체적 계산

행렬식 보조정리에 의해 $A+UV^*$가 가역일 필요충분조건은 $I+V^*A^{-1}U$가 가역인 것이다. $A=I$이고 두 벡터 $a,b$로 구성된 경우 $\det(I+ab^*)=1+b^*a$이다. $(ab^*)^2=(b^*a)ab^*$를 이용하여

$$ (I+ab^*)\left(I-\frac{ab^*}{1+b^*a}\right)=I+\left(1-\frac{1+b^*a}{1+b^*a}\right)ab^*=I.$$

따라서 역행렬 공식이 나온다. 분모가 0이면 행렬식 보조정리에 의해 실제로 특이하므로 그 조건을 제거할 수 없다. $a=(1,2)^T,b=(2,0)^T$이면 $I+ab^T=\begin{pmatrix}3&0\\4&1\end{pmatrix}$이고 역은 $\begin{pmatrix}1/3&0\\-4/3&1\end{pmatrix}$이다. 큰 행렬의 반복 역행렬 계산에서 작은 크기의 갱신을 활용할 수 있다.

## 3.6. 직합, Hadamard 곱, Kronecker 곱

$$A\oplus B=\begin{pmatrix}A&0\\0&B\end{pmatrix},\quad (A\circ B)_{ij}=a_{ij}b_{ij},\quad A\otimes B=(a_{ij}B)_{ij}.$$

Hadamard 곱은 동일 크기이고, $A\in F^{m\times n}$, $B\in F^{p\times q}$의 Kronecker 곱은 $mp\times nq$이다. 직합 행렬은 부분공간 직합에 대해 각각 독립적으로 작용하는 선형사상을 나타낸다.

$$ (A\otimes B)(C\otimes D)=AC\otimes BD,\quad (A\otimes B)^*=A^*\otimes B^*.$$

첫 번째 항등식은 $(i,j)$ 블록이 $\sum_k a_{ik}c_{kj}BD$라는 점에서 성립한다. 가역인 정사각행렬의 경우 $(A\otimes B)^{-1}=A^{-1}\otimes B^{-1}$이다. 일반적으로 $A\otimes B\ne B\otimes A$이다.

### 직합과 Kronecker 곱의 추가 성질

호환되는 블록 크기에서 $(A\oplus B)+(C\oplus D)=(A+C)\oplus(B+D)$, $(A\oplus B)(C\oplus D)=AC\oplus BD$이고, 가역인 정사각 블록에서는 $(A\oplus B)^{-1}=A^{-1}\oplus B^{-1}$이다. 여러 행렬의 직합은 $\bigoplus_{j=1}^k A_j$로 표현한다. 이 연산은 각 좌표 블록에 독립적인 선형사상이 작용한다는 의미다.

**Kronecker 곱의 성질.** $A\in F^{m\times m},B\in F^{n\times n}$인 경우

$$\operatorname{tr}(A\otimes B)=\operatorname{tr}A\operatorname{tr}B,\qquad\det(A\otimes B)=(\det A)^n(\det B)^m.$$

첫 식은 대각블록 $a_{ii}B$의 대각합을 더한다. 둘째 식은 복소수로 확장해 각각 삼각화하면 $A\otimes B$도 닮음으로 삼각화되어 대각원소가 $a_{ii}b_{jj}$ 꼴이 됨을 이용한다 (5장). 실수 행렬에 대해서도 복소수에서 계산한 동일한 다항식 항등식이 성립한다. $D=\operatorname{diag}(d_1,\ldots,d_k)$이면 $D\otimes A=d_1A\oplus\cdots\oplus d_kA$이며, 행벡터 $x^T$와 열벡터 $y$의 Kronecker 곱은 $x^T\otimes y=yx^T$이다.

수평 블록 결합에서 $[A_1\ A_2]\otimes B=[A_1\otimes B\ A_2\otimes B]$는 성립한다. 그러나 $A\otimes[B_1\ B_2]$와 $[A\otimes B_1\ A\otimes B_2]$는 일반적으로 열 순서가 다르다. 예컨대 $A=I_2,B_1=(1),B_2=(2)$이면 앞쪽은 $\begin{pmatrix}1&2&0&0\\0&0&1&2\end{pmatrix}$이고 뒤쪽은 $\begin{pmatrix}1&0&2&0\\0&1&0&2\end{pmatrix}$이다. 이러한 차이는 7장에서 교환행렬로 표현하게 된다.

---

## 연습문제

1. $A$의 행렬식의 각 열에 대한 선형성과 행렬 전체의 비선형성을 구별하는 반례를 구성하라.
2. Woodbury 항등식을 직접 곱하여 증명하고 가역성에 필요한 조건을 적어라.

### 기존 연습문제 1

1. 가역 정사각행렬 $A,B$에 대해 $(AB)^{-1} = B^{-1}A^{-1}$임을 증명하라.

2. 다음 행렬의 역행렬을 구하라.
    $\begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$

3. 정사각행렬 $A$의 역행렬 $A^{-1}$에 대해
    $\det(A^{-1}) = \frac{1}{\det(A)}$임을 증명하라.

4. 크래머 공식을 이용하여 다음 연립방정식의 해를 구하라.
    (1) $\begin{cases} 5x + 3y = 2 \\ 4x - y = 5 \end{cases}$  
    (2) $\begin{cases} x - 2y + 3z = 8 \\ 2x + 4y - 3z = 6 \\ 3x + 4y + 6z = 30 \end{cases}$

## 원본 내용 대응

- 본 장의 통합 범위: 기존 노트 01의 행렬식·여인수·역행렬·블록행렬·Schur 보완·대각합·직합·직적. 반복된 정의는 하나로 정리하고 가정·계산·증명·반례·기존 연습문제는 주제에 맞게 재배치하였다.

## 참고문헌

- Strang, MIT 18.06, 행렬식과 소거; Petersen & Pedersen, *The Matrix Cookbook* (2012). [DTU 공식 자료](https://www2.imm.dtu.dk/pubdb/pubs/3274-full.html).
