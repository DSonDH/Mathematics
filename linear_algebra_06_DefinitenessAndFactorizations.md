# 6. 양정치행렬과 행렬분해

> **공통 표기.** 유한차원 벡터공간, 체 $F=\mathbb R$ 또는 $\mathbb C$를 기본으로 한다. 벡터는 열벡터이며 $A^*=\overline A^T$이다. 실수에서는 $A^*=A^T$이다. 내적은 두 번째 인수에 선형인 $\langle u,v\rangle=u^*v$를 사용한다. $r(A)=\operatorname{rank}A$, $\operatorname{Col}(A)=\operatorname{im}A$로 쓴다.

## 전체 학습 순서

[1. 대수구조와 벡터공간](linear_algebra_01_VectorSpaces.md) · [2. 선형사상과 계수](linear_algebra_02_LinearMapsAndRank.md) · [3. 행렬식과 행렬 연산](linear_algebra_03_DeterminantsAndMatrixOperations.md) · [4. 내적과 정사영](linear_algebra_04_InnerProductsAndProjections.md) · [5. 고윳값과 대각화](linear_algebra_05_EigenvaluesAndSpectralTheory.md) · [6. 양정치성과 행렬분해](linear_algebra_06_DefinitenessAndFactorizations.md) · [7. 행렬미적분과 최적화](linear_algebra_07_MatrixCalculusAndOptimization.md) · [8. 통계학과 데이터 분석](linear_algebra_08_StatisticsAndDataAnalysis.md)

TODO: 개념 추가: 쌍선형형식과 반쌍선형형식, Sylvester 관성법칙의 상세 증명, 극분해(Polar decomposition), 행렬의 조건수, Schur 곱 정리

행렬의 분해란 하나의 행렬을 두개 또는 세 개 이상의 단순한 구조를 지닌 행렬들의 곱으로 표현하는 절차를 말한다. 회귀분석에 자주 사용되는 LU분해, Cholesky 분해, QR분해, 특잇값 분해 (singular value decomposition, SVD)가 있다. 이런 행렬의 분해는 행렬의 역행렬을 계산하거나 연립선형방정식을 푸는 데 중요한 역할을 하고, 현대 데이터과학의 핵심인 행렬연산을 빠르게 하기 위해서는 필수적이다.

## 6.1. 양정치성과 Gram 행렬

이 절에서 행렬은 자기수반이라고 가정한다. $A\succ0$은 모든 $x\ne0$에 대해 $x^*Ax>0$, $A\succeq0$은 모든 $x$에 대해 $x^*Ax\ge0$임을 뜻한다. 음정치, 음반정치는 부호를 바꾼 조건이며, 부정치 (indefinite)는 양수와 음수 값을 모두 취하는 경우다.

**정리.** $A\succ0$일 필요충분조건은 모든 고윳값이 양수인 것이다. PSD에서는 모두 음이 아닌 것이 동치다.

**증명.** $A=QDQ^*$에서 $z=Q^*x$로 두면 $x^*Ax=\sum_i\lambda_i|z_i|^2$이다. 충분성은 즉시 따르고 필요성은 $z=e_i$를 취한다. $\square$

**Gram 행렬.** 
$A = X^TX$ 형태의 행렬을 그람 행렬이라 하며:
* 항상 양반정치이다
* $X$가 열 최대계수 행렬이면 양정치이다
* $XX^T$도 그람 행렬이며, $X^TX$와 같은 양정치성질을 갖는다
FIXME: 	\(X^TX,\ XX^T\)의 양정치성을 동일시


$G=X^*X$는 $x^*Gx=\|Xx\|^2\ge0$이므로 PSD이며, 열들이 독립일 때에만 PD이다. $G_{ij}=\langle x_i,x_j\rangle$이다. 역으로 모든 PSD 행렬은 $G=R^*R$ 꼴로 표현된다. 스펙트럼 분해에서 음이 아닌 고윳값의 제곱근을 취하면 된다.

**Sylvester 판정법.** 자기수반 $A$는 모든 선도 주행렬식이 양수일 때에만 PD이다. PSD의 필요충분조건은 모든 주행렬식이 음이 아닌 것이다 (선도 주행렬식만으로는 부족하다).
FIXME: 양반정치행렬에 대한 Sylvester 판정법 오류

PD 판정의 증명: PD이면 각 선도 주행렬도 PD이므로 행렬식이 양수다. 역으로 첫 대각원소 $a>0$에 대한 Schur 보완의 선도 주행렬식은 대응 원래 주행렬식을 $a$로 나눈 값이다. 귀납적으로 Schur 보완이 PD이고 이차형식을 완전제곱하면 전체 행렬이 PD이다. PSD 판정의 역방향은 $A+\varepsilon I$의 각 선도 주행렬식이 해당 주행렬식들의 비음수 합과 양의 $\varepsilon^k$ 항으로 이루어져 PD임을 이용하고 $\varepsilon\downarrow0$을 취한다.

* **Sylvester 판정법 (선행 주 소행렬식 판정법):**
  
  $n \times n$ 대칭행렬 $A$의 선행 주 소행렬식(leading principal minor)을 다음과 같이 정의한다:

  $$D_k = \det(A_k), \quad k = 1, 2, \ldots, n$$
  여기서 $A_k$는 $A$의 좌상단 $k \times k$ 부분행렬이다.
  
  **양정치 판정:**
  $$D_1 > 0, D_2 > 0, \ldots, D_n > 0 \quad \Leftrightarrow \quad A \text{는 양정치행렬}$$
  
  **음정치 판정:**
  $$D_1 < 0, D_2 > 0, D_3 < 0, \ldots, (-1)^n D_n > 0 \quad \Leftrightarrow \quad A \text{는 음정치행렬}$$
  (즉, 선행 주 소행렬식의 부호가 교대로 나타나고, $(-1)^n D_n > 0$를 만족)

  **예시:**
  - $2 \times 2$ 양정치: $a_{11} > 0$이고 $\det(A) > 0$
  - $2 \times 2$ 음정치: $a_{11} < 0$이고 $\det(A) > 0$
  - $3 \times 3$ 음정치: $D_1 < 0$, $D_2 > 0$, $D_3 < 0$

  **주의:** 양반정치 또는 음반정치의 판정은 $\geq$ 또는 $\leq$로 판정하며, 하나 이상의 부등호가 등호로 바뀐다.

행렬식이 양수라는 사실만으로 PD는 보장되지 않는다. $-I_2$는 행렬식 1이지만 음정치다.

### 양정치성의 판정과 합동성질

실수에서 일반 행렬 $A$의 이차형식은 $x^TAx=x^T(A+A^T)x/2$이다. 스칼라를 전치해도 값이 같아 $x^TAx=x^TA^Tx$이기 때문이다. 따라서 이 노트는 PD와 PSD를 정의할 때 자기수반행렬로 제한한다. 모든 $x$에서 이차형식이 양수라는 조건만 쓰면 비대칭행렬의 대칭부분에 대한 판정임을 구분해야 한다.

**PSD는 PD를 포함한다.** 모든 고윳값이 0 이상인 조건이 PSD이고 반드시 0인 고윳값이 존재할 필요는 없다. 특이 PSD에서만 0인 고윳값이 존재한다. $A\succ0$이면 정칙이지만 역은 성립하지 않는다. 예를 들어 $-I$ 또는 $\operatorname{diag}(1,-1)$은 가역이지만 PD가 아니다. $A\succ0$의 대각원소는 $e_i^*Ae_i>0$이고, $A^{-1}\succ0$인 것은 고윳값이 역수로 바뀌기 때문이다. PD 행렬의 합은 PD이며 PSD 행렬의 합은 PSD이다.

$C$가 최대 열계수이면 $A\succ0$에서 $C^*AC\succ0$이다. 실제로 $x\ne0$일 때 $Cx\ne0$이고 $x^*C^*ACx=(Cx)^*A(Cx)>0$이다. PSD에서는 $C$의 계수와 관계없이 합동 결과가 PSD이다. $C$가 가역이면 합동변환은 양정치성을 양방향으로 보존한다. 더 일반적으로 Sylvester의 관성법칙에 의해 이차형식의 양, 음, 영 고윳값 개수는 가역 합동에서 보존된다. 이는 고윳값 자체의 보존과 구별한다. 양의 최대 부분공간 차원은 양 고윳값의 개수와 같고, 가역 좌표변환이 그 차원을 보존한다는 점에서 관성법칙을 확인할 수 있다.

### 주행렬식에 의한 음정치 및 PSD 판정

선도 주행렬식 $D_k=\det A[1:k,1:k]$라 하면 ND의 필요충분조건은 $(-1)^kD_k>0$이다. 이는 $-A$에 PD 판정법을 적용한 결과다. $2\times2$ 대칭행렬에서는 PD가 $a_{11}>0,\det A>0$, ND가 $a_{11}<0,\det A>0$에 해당한다. $\det A>0$만으로는 2차원에서도 PD가 보장되지 않는다.

PSD 판정에서 선도 주행렬식의 부호만 $\ge0$으로 바꾸면 충분하다는 주장은 틀리다. 예를 들어 $A=\operatorname{diag}(0,-1)$은 두 선도 주행렬식이 모두 0이지만 PSD가 아니다. 모든 주행렬식을 확인해야 한다. NSD에서는 $k$차의 모든 주행렬식에 $(-1)^k$를 곱한 값이 0 이상이어야 한다.

**계산 예제.** $H=\begin{pmatrix}2&1\\1&3\end{pmatrix}$는 $D_1=2,D_2=5$이므로 PD이다. 반면 $H=\operatorname{diag}(1,-1,-1)$은 $\det H=1$이지만 $e_2^THe_2=-1$이므로 부정치다. 이는 Hessian에서 행렬식 하나만으로 극소점을 판정할 수 없는 이유다.

Sylvester 판정의 충분조건을 더 구체적으로 보이면, $A=\begin{pmatrix}a&b^*\\b&C\end{pmatrix}$에서 첫 선도 주행렬식 $a>0$이다. $S=C-bb^*/a$의 각 $j$차 선도 주소행렬식은 $\det S_j=\det A_{j+1}/a>0$이다. 귀납적으로 $S\succ0$이다. 임의의 $(t,z)\ne0$에 대해 $(t,z)^*A(t,z)=a|t+b^*z/a|^2+z^*Sz>0$이다. $z\ne0$이면 두 번째 항이 양수이고 $z=0$이면 $t\ne0$이므로 첫 번째 항이 양수다. 이를 통해 가정이 결론을 보장함을 알 수 있다. 반대 방향에서는 각 선도 주소행렬에 대응하는 부분공간으로 이차형식을 제한하면 모두 PD이므로 고윳값의 곱인 행렬식이 양수다.

### Gram 행렬과 계수별 분해

$X:n\times p$, $r(X)=r$이면 $X^*X:p\times p$, $XX^*:n\times n$는 PSD이고 계수는 둘 다 $r$이다. $n>p$, $r=p$이면 전자는 PD이고 후자는 특이 PSD이다. $r<\min(n,p)$이면 둘 다 특이 PSD이다. $\operatorname{tr}(X^*X)=\operatorname{tr}(XX^*)=\sum_{ij}|x_{ij}|^2$이고 이 값이 0이면 $X=0$이다. $XX^*$의 각 성분은 행들 사이의 Gram 내적에 해당하며 복소수 내적 규약에 따른 켤레 순서에 주의한다.

PSD 행렬 $A=Q_r\Lambda_r Q_r^*$ ($r$개의 양 고윳값)에 대해 $L=Q_r\Lambda_r^{1/2}$는 $n\times r$ 최대 열계수이고 $A=LL^*$이다. 동시에 $B=\Lambda_r^{1/2}Q_r^*$는 $r\times n$ 최대 행계수이며 $A=B^*B$이다. 일반 대칭행렬에 대해 이런 분해가 가능한 것은 아니다. $LL^*$는 항상 PSD이므로 음의 고윳값이 있는 행렬은 표현할 수 없다. 특이 PSD에서 $A=MM^*$인 $n\times n$ 인수는 가역일 수 없다. $r=n$인 PD에서만 가역인 인수를 선택할 수 있다. 예를 들어 $\operatorname{diag}(2,0)$은 $L=(\sqrt2,0)^T$로 분해되나 정사각 가역 인수는 없다.

## 6.2. 제곱근, LU, Cholesky, QR

**PSD 제곱근.** $A=QDQ^*$가 PSD이면 $A^{1/2}=QD^{1/2}Q^*$는 유일한 PSD 제곱근이다. 유일성은 다른 PSD 제곱근 $B$가 $A=B^2$와 교환하여 각 고유공간을 보존하고 그 공간에서 $B^2=\lambda I$와 PSD 조건에 의해 $B=\sqrt\lambda I$가 된다는 점에서 따른다. 일반 행렬의 제곱근은 존재성 및 유일성이 보장되지 않는다.

**LU 분해.** 
FIXME: 모든 정사각행렬이 행 교환 없이 LU 분해된다는 주장

행 교환 없이 소거가 가능하면 $A=LU$ ($L$ 단위 하삼각, $U$ 상삼각)로 나타낸다. 일반적으로 행 교환을 포함한 $PA=LU$를 사용한다. 소거행렬의 역들을 모으면 $L$을 얻는다. $Ax=b$는 삼각방정식의 순차 해법으로 계산할 수 있다.

LU분해는 정방행렬을 하삼각행렬 (lower triangular matrix) 와 상삼각행렬 (upper triangular matrix)의 곱으로 분해하는 절차다. 즉 정방행렬 $A$가 어떤 하삼각행렬 $L$과 상삼각행렬 $U$이 존재하여 $A = LU$로 표현되면 이를 $A$의 LU분해라 정의한다. 

관련 성질
1. 모든 정방행렬 $A$는 LU분해가 가능하고, $A$가 대칭행렬이면 $U = L^T$다.
2. LU분해 변형으로 LDU분해가 있다. 이는 정방행렬 $A$를 $A= LDU$로 분해하는 절차자. $D$는 대각행렬이고, $L, U$는 모든 대각원소가 1인 하삼각, 상삼각 행렬이다.
3. 정방행렬 $A$가 정칙행렬이고 $A$의 LU분해로 $L$의 모든 대각원소가 1인 LU분해를 생각할 때, $A$의 LU분해는 유일하고 $\text{det}(A) = u_{11}u_{22}\cdots u_{nn} =\text{det}(D)$ 이다. 여기서 $u_{ii}$ 는 $U$행렬의 $i$번째 대각원소다.
4. 정방행렬 $A$가 대칭이고 양정치행렬이면 $A = U^TU= LL^T$의 분해가 가능하고 이 분해를 Cholesky분해라 부른다.

응용: 중회귀분석, 자기회귀모형

**Cholesky 분해.** $A\succ0$이면 유일하게 $A=LL^*$ ($L$ 하삼각, 대각원소 양수)로 분해된다. 첫 행·열에 대해 $A=\begin{pmatrix}a&b^*\\b&C\end{pmatrix}$라 하면 $a>0$, $C-bb^*/a\succ0$이다. 후자를 귀납적으로 $L_2L_2^*$로 분해하고 $L=\begin{pmatrix}\sqrt a&0\\b/\sqrt a&L_2\end{pmatrix}$로 두면 된다. 이 구성은 각 성분을 유일하게 결정한다.

응용:
- 연립방정식의 효율적 해법
- 몬테카를로 시뮬레이션에서 상관된 난수 생성
- 최적화 문제의 수치 안정성 향상

**QR 분해.** $A\in F^{m\times n}$, $r(A)=n$이면 $A=QR$, $Q^*Q=I_n$, $R$은 대각원소가 양수인 상삼각행렬이다. Gram–Schmidt에서 $r_{ji}=\langle q_j,a_i\rangle$ ($j<i$), $r_{ii}=\|w_i\|$로 정의하면 각 열의 분해가 성립한다. 계수가 부족해도 완전 QR은 적절한 직교기저 확장으로 구성할 수 있다. 수치계산에서는 Householder 또는 Givens 변환이 자주 사용된다.

응용: 중회귀모형 회귀계수 추정

### 행렬분해의 목적과 LU·LDU·LDL*의 구분

행렬분해는 복잡한 행렬을 삼각행렬·대각행렬·정규직교행렬 등으로 나타내 연립방정식, 행렬식, 수치계산을 쉽게 만드는 방법이다. 일반적인 LU는 대칭성이나 양정치성을 가정하지 않는다. 다만 행 교환 없는 LU는 항상 존재하지 않는다. 예를 들어 $A=\begin{pmatrix}0&1\\1&0\end{pmatrix}$에서 첫 피벗 0 때문에 단위 하삼각 $L$을 사용하는 LU가 불가능하다. 행 교환을 포함한 $PA=LU$는 가능하다.

**예제.** $A=\begin{pmatrix}2&4\\3&7\end{pmatrix}$에서 첫 행을 이용해 두 번째의 첫 성분을 제거할 때 배수는 $3/2$이다. 따라서 $L=\begin{pmatrix}1&0\\3/2&1\end{pmatrix}$, $U=\begin{pmatrix}2&4\\0&1\end{pmatrix}$이며 $LU=A$이다. $Ax=b$는 $Ly=b$, $Ux=y$로 차례대로 푼다. 단위 하삼각 $L$과 가역 상삼각 $U$의 LU가 존재할 때 유일하다. 두 분해 $L_1U_1=L_2U_2$에서 $L_2^{-1}L_1=U_2U_1^{-1}$는 단위 하삼각이면서 상삼각이므로 항등행렬이다. $\det A$는 $U$의 대각원소 곱이며 행 교환이 있으면 순열행렬의 부호를 고려한다.

피벗이 모두 영이 아닌 경우 $D=\operatorname{diag}(u_{ii})$로 두고 $U=D\tilde U$로 분리하면 $A=LD\tilde U$인 LDU 분해를 얻는다. 자기수반행렬의 적절한 비피벗 분해에서는 $\tilde U=L^*$이므로 $A=LDL^*$이다. 일반 대칭 LU에서 $U=L^T$라는 주장은 틀리다. $A\succ0$이면 $D$가 양의 대각행렬이고 $A=(LD^{1/2})(LD^{1/2})^*$로부터 Cholesky 분해를 얻는다. 부정치 대칭행렬에는 피벗 및 $2\times2$ 대각블록이 필요할 수 있다.

### Cholesky 분해의 계산, PSD의 주의점

실수에서 성분별로 $l_{jj}=\sqrt{a_{jj}-\sum_{k<j}l_{jk}^2}$, $l_{ij}=(a_{ij}-\sum_{k<j}l_{ik}l_{jk})/l_{jj}$ ($i>j$)이다. 이는 $a_{ij}=\sum_{k\le\min(i,j)}l_{ik}l_{jk}$에서 미지 원소를 풀어 얻는다. 양정치이면 Schur 보완도 양정치여서 제곱근의 내부가 양수다.

**예제.** $A=\begin{pmatrix}4&2\\2&3\end{pmatrix}$이면 $l_{11}=2,l_{21}=1,l_{22}=\sqrt2$이므로 $L=\begin{pmatrix}2&0\\1&\sqrt2\end{pmatrix}$이다. $LL^T=A$이고 $L$의 대각성분은 양수다. PD에서는 유일하지만 특이 PSD에서 비음수 대각을 허용하면 유일성이 자동으로 성립하지 않고 0 피벗의 처리 조건이 필요하다. 예를 들어 $A=\operatorname{diag}(0,1)$에 대해 $L=\begin{pmatrix}0&0\\a&b\end{pmatrix}$, $a^2+b^2=1$, $b\ge0$이면 모두 $LL^T=A$이다. PSD에 대해 항상 성립하는 안전한 분해는 6.1절의 $Q_r\Lambda_r^{1/2}$ 인수다.

### 행렬 제곱근과 Cholesky 인수의 차이

정사각행렬의 제곱근 $B$는 $B^2=A$를 만족해야 한다. 위 Cholesky 예제의 $L$은 $LL^T=A$를 만족하지만 $L^2\ne A$이므로 제곱근 행렬이 아니다. PSD에서는 자기수반 PSD 제곱근이 유일한 것이지 모든 제곱근이 유일한 것이 아니다. $I$의 제곱근은 $I,-I$뿐 아니라 여러 대합행렬도 가능하다. 실수 1차 행렬 $(-1)$은 실수 제곱근이 존재하지 않는다.

$A=\operatorname{diag}(4,9)$의 PSD 제곱근은 $\operatorname{diag}(2,3)$이다. PD에서 $(A^{1/2})^{-1}=(A^{-1})^{1/2}$, $\det A^{1/2}=\sqrt{\det A}$는 양의 고윳값에 적용한 결과다. $A\succ0$의 분수 거듭제곱과 로그는 $A^\alpha=Q\operatorname{diag}(\lambda_i^\alpha)Q^*$, $\log A=Q\operatorname{diag}(\log\lambda_i)Q^*$로 정의한다. PD 행렬 두 개의 제곱근은 일반적으로 서로 교환하지 않는다.

**Newton 반복.** $A\succ0$에 대해 $X_0=I$, $X_{k+1}=(X_k+X_k^{-1}A)/2$로 두면 모든 $X_k$는 $A$와 교환하고 양정치다. 스펙트럼 분해를 대입하면 각 고유좌표의 스칼라 반복 $x_{k+1}=(x_k+\lambda/x_k)/2$로 환원된다. $x_k>0$에서 $x_{k+1}-\sqrt\lambda=(x_k-\sqrt\lambda)^2/(2x_k)\ge0$이고 $x_k\ge\sqrt\lambda$이면 $x_{k+1}\le x_k$이다. 따라서 첫 반복 이후 감소하며 양의 하계가 있고, 극한은 고정점 $\sqrt\lambda$이다. 이 식은 제곱근을 위한 Newton 반복이며 Newton–Schulz라는 이름의 다른 반복식과 구별한다. 일반 행렬에서는 같은 수렴을 무조건 주장할 수 없다.

### QR과 최소제곱 계산

$A=QR$, $Q^*Q=I_p$이면 $Q Q^*$가 열공간의 정사영이다. $b=QQ^*b+(I-QQ^*)b$로 분해하면

$$\|Ax-b\|^2=\|Rx-Q^*b\|^2+\|(I-QQ^*)b\|^2.$$

$A$가 최대 열계수이면 $R$이 가역이므로 $Rx=Q^*b$를 후진대입으로 풀 수 있다. 정규방정식을 구성하면 조건수는 $\kappa_2(A^*A)=\kappa_2(A)^2$가 되어 수치적으로 불안정할 수 있다. QR이나 SVD를 사용하면 이러한 문제가 완화된다. 고전 Gram–Schmidt는 이론적으로 정확하지만 유한정밀도 계산에서 직교성 손실이 나타날 수 있어 수정 Gram–Schmidt, Givens, Householder를 선택할 수 있다.

**원본 QR 예제.** $A=\begin{pmatrix}1&1\\0&1\\1&0\end{pmatrix}$의 첫 두 열을 4장의 예제처럼 정규직교화하면

$$Q=\begin{pmatrix}1/\sqrt2&1/\sqrt6\\0&2/\sqrt6\\1/\sqrt2&-1/\sqrt6\end{pmatrix},\quad R=\begin{pmatrix}\sqrt2&1/\sqrt2\\0&\sqrt{3/2}\end{pmatrix}.$$

$Q$의 두 열은 단위벡터이고 내적이 0이므로 $Q^TQ=I_2$이다. 첫 열에 $\sqrt2$를 곱하면 $(1,0,1)^T$, 두 번째 열의 표현은 $q_1/\sqrt2+q_2\sqrt{3/2}=(1,1,0)^T$이므로 $QR=A$이다. $Q$는 직사각행렬이라 $QQ^T\ne I_3$이지만 원래 열공간의 정사영을 이룬다.

## 6.3. 특잇값 분해 (Singular value decomposition)

**정리.** 모든 $A\in F^{m\times n}$에 대해

$$A=U\Sigma V^*,\quad U^*U=I_m,\ V^*V=I_n,$$

여기서 $\Sigma\in\mathbb R^{m\times n}$는 직사각 대각행렬이고 대각원소 $\sigma_1\ge\cdots\ge\sigma_{\min(m,n)}\ge0$을 특잇값이라 한다.

**증명.** $A^*A$는 PSD이므로 정규직교 고유벡터 $v_i$와 고윳값 $\sigma_i^2$를 가진다. 양의 특잇값에 대해 $u_i=Av_i/\sigma_i$로 정의하면 $u_i^*u_j=v_i^*A^*Av_j/(\sigma_i\sigma_j)=\delta_{ij}$이다. 영의 특잇값에 대해서는 $Av_i=0$이다. 양의 특잇값에 대응하는 $u_i$들을 전체 공간의 정규직교기저로 확장하면 $AV=U\Sigma$가 성립하므로 결론을 얻는다. $\square$

$r=r(A)$라 하면 compact SVD는 $A=U_r\Sigma_rV_r^*$, rank-$k$ 절단 SVD는 $A_k=\sum_{i=1}^k\sigma_i u_iv_i^*$이다. $AA^*$와 $A^*A$의 0이 아닌 고윳값은 모두 $\sigma_i^2$이다. SVD는 직사각행렬에도 성립하며 고윳값 분해와 동일하지 않다.

**SVD의 응용:**
- 데이터 압축 및 차원 축소
- 최소제곱 문제의 해법
- 주성분 분석(PCA)
- 이미지 처리 및 신호 처리
- 추천 시스템
- 행렬의 의사역행렬(pseudoinverse) 계산

### SVD의 차원과 네 부분공간의 관계

$A:m\times n$, $r=r(A)$, $s=\min(m,n)$일 때 완전 SVD는 $U:m\times m$, $\Sigma:m\times n$, $V:n\times n$이다. thin 또는 economy SVD는 $U_s:m\times s,\Sigma_s:s\times s,V_s:n\times s$이고 영 특잇값을 포함할 수 있다. compact SVD는 $r$개의 양의 특잇값만 포함하는 정확한 분해이고, truncated SVD는 $k<r$개의 성분만 유지하는 근사다. 문헌에 따라 reduced SVD가 thin 또는 compact를 의미하므로 차원을 명시한다.

$$A^*A=V\Sigma^*\Sigma V^*,\qquad AA^*=U\Sigma\Sigma^*U^*.$$

양의 특잇값 각각에 대해 $Av_i=\sigma_i u_i$, $A^*u_i=\sigma_i v_i$이다. $v_{r+1},\ldots,v_n$은 $\ker A$의 기저, $u_{r+1},\ldots,u_m$은 $\ker A^*$의 기저다. 양의 특잇값에 대응하는 $v_i$는 행공간, $u_i$는 열공간을 생성한다. 그러므로 SVD는 네 기본 부분공간의 정규직교기저를 한 번에 제공한다. $\sigma_i=0$에서는 $Av_i/\sigma_i$를 계산해서는 안 되며 정규직교기저 확장을 사용한다. $A$가 대칭 PSD이면 스펙트럼 분해와 SVD를 일치하게 선택할 수 있다. 대칭이지만 음의 고윳값이 있는 경우 특잇값은 절댓값이다.

### 특잇값 분해의 상세 계산 예제

원래 노트의 $A=\begin{pmatrix}1&1\\0&1\\1&0\end{pmatrix}$를 사용한다. $A^TA=\begin{pmatrix}2&1\\1&2\end{pmatrix}$의 특성다항식은 $(t-3)(t-1)$이다. 특잇값은 $\sigma_1=\sqrt3,\sigma_2=1$이고 $v_1=(1,1)^T/\sqrt2,v_2=(1,-1)^T/\sqrt2$이다.

$$u_1=\frac{Av_1}{\sqrt3}=\frac1{\sqrt6}(2,1,1)^T,\quad u_2=Av_2=\frac1{\sqrt2}(0,-1,1)^T.$$

두 벡터는 서로 직교한다. $A^Tu_3=0$을 만족하는 단위벡터를 택하면 $u_3=(1,-1,-1)^T/\sqrt3$이다. 따라서

$$U=\begin{pmatrix}2/\sqrt6&0&1/\sqrt3\\1/\sqrt6&-1/\sqrt2&-1/\sqrt3\\1/\sqrt6&1/\sqrt2&-1/\sqrt3\end{pmatrix},\quad \Sigma=\begin{pmatrix}\sqrt3&0\\0&1\\0&0\end{pmatrix},\quad V^T=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}.$$

$U^TU=I_3$, $V^TV=I_2$이고 $AV=[\sqrt3u_1\ u_2]$를 직접 확인하면 $A=U\Sigma V^T$이다. 특이벡터의 부호는 좌우 벡터를 동시에 반전할 때 동일한 분해를 준다. 원본 예제의 두 번째 왼쪽 특이벡터 및 영공간 벡터는 이 행렬과 맞지 않아 수정하였다.

**정사각행렬의 행렬식.** $|\det A|=\prod_{i=1}^n\sigma_i$이다. 특이행렬의 경우 영 특잇값도 곱해야 하므로 값이 0이다. 양의 특잇값만 곱한 값은 전체 행렬식의 절댓값이 아니다. 가역 실수에서는 직교인수의 부호 때문에 $\det A=\pm\prod_i\sigma_i$이고, 복소수에서는 절댓값만 같은 관계가 성립한다.

## 6.4. 행렬 노름과 저계수 근사

$$\|A\|_F^2=\operatorname{tr}(A^*A)=\sum_i\sigma_i^2,\qquad \|A\|_2=\max_{x\ne0}\frac{\|Ax\|}{\|x\|}=\sigma_1.$$

두 번째는 SVD에서 $z=V^*x$로 놓아 $\|Ax\|^2=\sum_i\sigma_i^2|z_i|^2\le\sigma_1^2\|x\|^2$이며 $x=v_1$에서 등호가 성립하는 것으로 증명한다.

**Eckart–Young–Mirsky 정리.** $0\le k<r(A)$일 때 $A_k$는 계수 $k$ 이하 행렬 중 두 노름 모두에서 최적 근사이며

$$\min_{r(B)\le k}\|A-B\|_2=\sigma_{k+1},\quad \min_{r(B)\le k}\|A-B\|_F^2=\sum_{i>k}\sigma_i^2.$$

**증명.** 계수 제약으로 $B$의 핵과 $\operatorname{span}(v_1,\ldots,v_{k+1})$의 교집합은 영이 아닌 벡터를 포함한다. 그 단위벡터에 대해 $\|(A-B)x\|=\|Ax\|\ge\sigma_{k+1}$이므로 첫 하계가 성립한다. Frobenius 노름은 $P$를 $B$의 열공간 정사영으로 놓아 $\|A-B\|_F^2\ge\|(I-P)A\|_F^2=\sum_i\sigma_i^2(1-\|Pu_i\|^2)$로 하계화한다. $0\le\|Pu_i\|^2\le1$, $\sum_{i=1}^m\|Pu_i\|^2=r(B)\le k$이므로 감소하는 가중치 $\sigma_i^2$의 가중합은 최대 $\sum_{i\le k}\sigma_i^2$이다. 두 하계 모두 $B=A_k$에서 달성된다. $\square$

### 행렬 노름의 기본 성질 및 Schur 삼각화

Frobenius 노름은 행렬을 벡터화한 Euclidean 노름이므로 삼각부등식과 양의 정부호성, 절대동차성이 성립한다. $\|A^*\|_F=\|A\|_F$이다. $\|AB\|_F^2=\sum_j\|Ab_j\|^2\le\|A\|_2^2\sum_j\|b_j\|^2=\|A\|_2^2\|B\|_F^2$이고 $\|A\|_2\le\|A\|_F$이므로 Frobenius 노름은 부분곱 노름이다. 스펙트럼 노름도 $\|ABx\|\le\|A\|_2\|B\|_2\|x\|$에서 부분곱 성질을 얻는다. SVD를 통해

$$\|A^*\|_2=\|A\|_2,\qquad\|A\|_2\le\|A\|_F\le\sqrt{r(A)}\|A\|_2$$

이다. 유니터리행렬 $Q,R$에 대해 크기가 호환되면 $\|QAR\|_2=\|A\|_2$, $\|QAR\|_F=\|A\|_F$이다. 노름 보존과 대각합의 순환으로 각각 확인한다.

**Schur 삼각화.** 복소 정사각행렬마다 $A=UTU^*$인 유니터리 $U$와 상삼각 $T$가 존재한다. 증명: 단위 고유벡터 하나를 택하여 정규직교기저로 확장하면 행렬은 $\begin{pmatrix}\lambda&*\\0&A_1\end{pmatrix}$ 꼴이다. 아래 블록 $A_1$에 같은 절차를 귀납 적용한다. 대각성분은 고윳값이다. 따라서 $\sum_i|\lambda_i|^2\le\|T\|_F^2=\|A\|_F^2$이고 등호는 $T$가 대각일 때, 즉 $A$가 정규일 때 성립한다. 이는 일반 행렬에 대한 Schur 고윳값 부등식이며 대칭행렬에서는 등호다.

### 저계수 근사의 오차 예시

6.3절의 $A$를 계수 1로 근사하면 $A_1=\sqrt3u_1v_1^T=\begin{pmatrix}1&1\\1/2&1/2\\1/2&1/2\end{pmatrix}$이다. $A-A_1=\begin{pmatrix}0&0\\-1/2&1/2\\1/2&-1/2\end{pmatrix}$이고 Frobenius 노름 제곱은 1이다. 스펙트럼 노름도 $\sigma_2=1$이다. $k<r$에서 절단 SVD가 양 노름의 최적 근사라는 사실은 본문의 정리에서 보장된다. $\sigma_k=\sigma_{k+1}$이면 최적 절단 공간은 유일하지 않을 수 있다.

## 6.5. 일반화역행렬과 Moore–Penrose 역행렬

일반화역행렬 $G$는 $AGA=A$를 만족하는 행렬이다. 일반적으로 유일하지 않다. 이에 다음 네 조건을 모두 요구하면 Moore–Penrose 역행렬 $A^+$를 얻는다.

$$AA^+A=A,\quad A^+AA^+=A^+,\quad (AA^+)^*=AA^+,\quad (A^+A)^*=A^+A.$$

**정리.** 모든 행렬의 Moore–Penrose 역행렬은 유일하고 $A^+=V_r\Sigma_r^{-1}U_r^*$이다.

**증명.** SVD 식을 네 조건에 대입하면 존재성이 확인된다. 임의의 해 $G$를 잡으면 $AG$와 $GA$는 자기수반 멱등이다. $AGA=A$ 때문에 $\operatorname{im}AG=\operatorname{im}A$이고 $\ker GA=\ker A$이다. 따라서 $AG$와 $GA$는 각각 해당 열공간 및 행공간에 대한 유일한 정사영이다. 두 해 $G,H$에 대해 $G=GAG=GAH=HAH=H$이다. $\square$

모든 최소제곱해는 $x=A^+b+(I-A^+A)z$로 주어진다. 왜냐하면 $AA^+b=P_{\operatorname{im}A}b$이고 두 해의 차는 $\ker A$에 속하기 때문이다. $A^+b\in\operatorname{im}A^*$이므로 핵에 직교하며, 따라서 유일한 최소 노름 최소제곱해다.

### 일반화역행렬과 pseudoinverse의 추가 관계

$AGA=A$인 일반화역 $G$에 대해 $(AG)^2=AGAG=AG$, $(GA)^2=GAGA=GA$이다. 그러나 둘 다 자기수반이라는 보장은 없다. $A$가 가역이면 양쪽에 역을 곱하면 $G=A^{-1}$이다. 특이행렬에서는 예를 들어 $A=\operatorname{diag}(1,0)$의 일반화역 $G$는 $g_{11}=1$이면 충분하며 나머지 원소는 자유롭다. Moore–Penrose 네 조건을 모두 요구하면 $G=\operatorname{diag}(1,0)$뿐이다.

$r(A)=n$인 최대 열계수 행렬이면 $A^+=(A^*A)^{-1}A^*$, $r(A)=m$인 최대 행계수 행렬이면 $A^+=A^*(AA^*)^{-1}$이다. 네 조건에 대입해 확인할 수 있다. 일반적으로 $(A^*A)^+=V_r\Sigma_r^{-2}V_r^*$이므로 $(A^*A)^+A^*=V_r\Sigma_r^{-1}U_r^*=A^+$이다. $AA^+=U_rU_r^*$는 열공간 정사영이며 $A^+A=V_rV_r^*$는 행공간 정사영이다. $r(AA^+)=r(A^+A)=r(A)$이다.

**예제.** $A=\begin{pmatrix}1&1\\2&2\end{pmatrix}=uv^T$ ($u=(1,2)^T,v=(1,1)^T$)이면 단일 양 특잇값은 $\|u\|\|v\|=\sqrt{10}$이다. $A^+=vu^T/(\|u\|^2\|v\|^2)=\frac1{10}\begin{pmatrix}1&2\\1&2\end{pmatrix}$이다. $b=(1,0)^T$에 대해 최소노름 최소제곱해는 $(1/10,1/10)^T$이고 모든 최소제곱해는 여기에 $t(1,-1)^T$를 더한 것이다. 적합벡터는 $(1/5,2/5)^T$로 모든 해에서 동일하며 잔차는 열공간에 직교한다.

## 6.6. 행렬부등식

**Rayleigh 몫.** $A=A^*$, $x\ne0$이면

$$\lambda_{\min}(A)\le\frac{x^*Ax}{x^*x}\le\lambda_{\max}(A).$$

스펙트럼 분해를 적용하면 이 몫은 고윳값들의 가중평균이며, 양 끝은 대응 고유벡터에서 달성된다. $B\succ0$이면 $z=B^{1/2}x$를 대입하여 $x^*Ax/(x^*Bx)$의 극값이 $B^{-1/2}AB^{-1/2}$의 최소·최대 고윳값임을 얻는다. 이 행렬은 $B^{-1}A$와 닮음이다.

**Cauchy–Schwarz의 행렬형.** 같은 크기의 행렬에 대해 $|\operatorname{tr}(A^*B)|^2\le\|A\|_F^2\|B\|_F^2$이다. Frobenius 내적에 벡터 공간의 Cauchy–Schwarz를 적용하면 된다. 또한 $M\succ0$이면

$$|u^*v|^2\le(u^*Mu)(v^*M^{-1}v).$$

$M^{1/2}u$, $M^{-1/2}v$에 적용한다. 등호는 두 변환 벡터가 선형종속인 경우다 (영벡터 포함).

**Hadamard 부등식.** $A\succeq0$이면 $\det A\le\prod_i a_{ii}$이다. $A=G^*G$로 두면 Gram–Schmidt에서 행렬식은 직교화된 열들의 노름 제곱의 곱이며 각 노름이 원래 열의 노름 이하이다. 종속인 경우 행렬식이 0이다. PD에서는 등호가 대각행렬과 동치다. PSD에서는 대각성분 하나가 0이어도 양변이 0이므로 대각행렬이 아닌 등호 사례가 존재한다.

**Loewner 순서.** $A\preceq B$는 $B-A\succeq0$을 뜻한다. Courant–Fischer 최소최대 정리에 따라 같은 순서로 배열한 고윳값들에 대해 $\lambda_i(A)\le\lambda_i(B)$이다. $B-A\succ0$이면 $B-A\succeq cI$인 $c>0$가 존재하여 부등식이 엄격하다. 최소최대 정리의 증명은 아래에서 구체적으로 제시한다.

**PD 곱의 경계.** $A,B\succ0$이면 $AB$는 자기수반이 아닐 수 있으나 $B^{1/2}AB^{1/2}$와 닮음이며 양의 실수 고윳값을 갖는다. $\lambda_{\min}(A)B\preceq B^{1/2}AB^{1/2}\preceq\lambda_{\max}(A)B$이므로 각 고윳값은 $\lambda_{\min}(A)\lambda_{\min}(B)$와 $\lambda_{\max}(A)\lambda_{\max}(B)$ 사이에 있다.

**Minkowski 행렬식 부등식 (심화).** $A,B\succeq0$에 대해 $\det(A+B)^{1/n}\ge\det A^{1/n}+\det B^{1/n}$이다. 양정치인 경우에는 $A^{-1/2}BA^{-1/2}$의 양의 고윳값에 대해 기본대칭합에 산술·기하평균 부등식을 적용하면 성립하며, 일반 PSD는 $\varepsilon I$를 더하고 극한을 취한다. 두 행렬이 모두 PD이면 등호는 양의 비례관계와 동치다. 특이 PSD에서는 양변이 모두 0인 등호도 가능하므로 같은 등호 조건을 무조건 적용하지 않는다.

구체적으로 $A$가 PD이고 $\lambda_1,\ldots,\lambda_n$이 $A^{-1/2}BA^{-1/2}$의 양의 고윳값이면 $g=(\prod_i\lambda_i)^{1/n}$이다. $k$원소 부분집합에 대한 모든 $\prod_{i\in S}\lambda_i$의 기하평균은 $g^k$이므로 산술평균이 그 이상이다. 따라서 $\prod_i(1+\lambda_i)\ge\sum_{k=0}^n\binom nk g^k=(1+g)^n$이고 양변에 $\det A$를 곱한 뒤 $n$제곱근을 취하면 된다.

### Courant–Fischer 최소최대 정리의 증명

자기수반행렬의 고윳값을 $\lambda_1\ge\cdots\ge\lambda_n$로 정렬한다. Rayleigh 몫 $R_A(x)=x^*Ax/(x^*x)$에 대해

$$\lambda_k=\max_{\dim S=k}\min_{x\in S\setminus\{0\}}R_A(x)=\min_{\dim T=n-k+1}\max_{x\in T\setminus\{0\}}R_A(x).$$

첫 등식: $S=\operatorname{span}(q_1,\ldots,q_k)$이면 최소값이 $\lambda_k$이다. 임의의 $k$차원 $S$는 $\operatorname{span}(q_k,\ldots,q_n)$과 영이 아닌 교집합을 갖는다 (차원 합이 $n+1$이기 때문이다). 그 교집합의 벡터에서 Rayleigh 몫은 $\lambda_k$ 이하이므로 어떤 $S$의 최소값도 $\lambda_k$를 초과할 수 없다. 두 번째 등식은 $T=\operatorname{span}(q_k,\ldots,q_n)$에서 최대값이 $\lambda_k$이고 임의의 $T$가 $\operatorname{span}(q_1,\ldots,q_k)$와 비자명하게 교차한다는 점으로 증명한다. 이로써 Loewner 순서에서 모든 고윳값의 단조성을 얻는다.

### 부등식의 등호 조건과 통계적 해석

Frobenius Cauchy–Schwarz에서 등호는 $\operatorname{vec}A,\operatorname{vec}B$의 선형종속, 즉 둘 중 하나가 영행렬이거나 비영행렬들이 스칼라배 관계일 때다. PD 가중 Cauchy–Schwarz에서는 $M^{1/2}u$, $M^{-1/2}v$의 선형종속이며 둘 다 비영이면 $Mu=cv$이다. 이는 가중거리나 최적 선형 추정 방향을 판정할 때 사용된다.

PSD Hadamard 등호의 반례는 $A=\begin{pmatrix}1&1&0\\1&1&0\\0&0&0\end{pmatrix}$이다. $\det A=0=1\cdot1\cdot0$이지만 대각행렬이 아니다. 정확히 말하면 PSD에서 모든 대각성분이 양수이면 특이한 경우 좌변 0, 우변 양수이므로 엄격한 부등식이다. 어느 대각성분이 0이면 해당 행과 열은 Gram 표현에서 영이므로 양변이 0이다. PD에서는 Gram 열들이 직교할 때만 등호이므로 대각행렬과 동치다. 공분산행렬의 행렬식은 일반화 분산을 측정하지만 대각 공분산이라고 항상 확률변수들이 독립인 것은 아니다 (공동정규 등 추가 조건 필요).

Minkowski 행렬식 부등식의 등호는 두 PSD 행렬이 모두 PD인 경우에는 양의 비례관계다. 하나가 PD이고 다른 행렬이 특이 PSD이면 앞선 산술·기하평균 전개의 $k=1$ 항을 보면 후자의 고윳값이 모두 같아야 하므로 영행렬인 경우에만 등호다. 두 행렬 모두 특이면 오른쪽은 0이고 $A+B$가 특이인 경우에만 등호다. PSD에서 $\ker(A+B)=\ker A\cap\ker B$이므로 이는 공통 비영 핵의 존재와 같다.

일반화 Rayleigh 몫과 Loewner 순서는 분산 최소화, 가중 최소제곱, 정보행렬의 비교에 활용된다. $A,B\succ0$, $A\preceq B$이면 $I\preceq A^{-1/2}BA^{-1/2}$이고 역을 취한 행렬의 고윳값은 1 이하이므로 $B^{-1}\preceq A^{-1}$이다. 행렬의 순서를 뒤집지 않는 스칼라 부등식과 혼동하지 않는다. 이와 같은 역순서 성질은 공분산과 정밀도행렬의 관계에서 유용하다.

---

## 연습문제

1. Gram 행렬의 PSD와 PD 조건을 증명하고 PSD이지만 Hadamard 등호를 만족하는 비대각행렬을 찾아라.
2. $A^+$를 SVD로 계산하고 $AA^+$ 및 $A^+A$의 계수와 상공간을 구하라.

## 원본 내용 대응

- 본 장의 통합 범위: 기존 노트 01의 제곱근·일반화역행렬·행렬 노름·행렬부등식, 05의 양정치·Gram·LU·LDU·Cholesky·QR·SVD, 08의 SVD 계산 예제. 반복된 정의는 하나로 정리하고 가정·계산·증명·반례·기존 연습문제는 주제에 맞게 재배치하였다.

## 참고문헌

- Axler, *Linear Algebra Done Right*, 4판, 7장; Petersen & Pedersen, *The Matrix Cookbook* (2012). [공식 자료](https://www2.imm.dtu.dk/pubdb/pubs/3274-full.html).
- Nicholas Hu, *The singular value decomposition*, [강의 노트](https://math.ucla.edu/~njhu/notes/nla/eig/svd/). 저계수 근사 정리.
