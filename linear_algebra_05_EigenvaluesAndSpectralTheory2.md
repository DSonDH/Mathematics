# 05. 고윳값과 스펙트럼 이론

## 5.5. 정규행렬과 스펙트럼 정리

## 5.5.1. 에르미트·반에르미트·유니터리·정규행렬

이 절에서는 $A\in\mathbb C^{n\times n}$이고, 표준내적은 $\langle x,y\rangle=x^*y$이다. 켤레전치 $A^*=\overline A^{\,T}$는 이 내적에 대한 수반행렬이다. 즉, 모든 $x,y\in\mathbb C^n$에 대해

$$
\langle Ax,y\rangle=(Ax)^*y=x^*A^*y=\langle x,A^*y\rangle
$$

이다. 실수행렬에서는 $A^*=A^T$이다.

| 행렬의 종류 | 정의 | 복소 고윳값의 범위 |
|---|---|---|
| 에르미트행렬 (Hermitian) (실행렬에서는 대칭행렬(Symmetric)) | $A^*=A$ | $\lambda\in\mathbb R$ |
| 반에르미트행렬 (skew-Hermitian) (실행렬에서는 반대칭행렬(Skew-Symmetric)) | $A^*=-A$ | $\lambda\in i\mathbb R$ |
| 유니터리행렬 (unitary) (실행렬에서는 직교행렬)| $A^*A=I$ | $\|\lambda\|=1$ |
| 정규행렬 (normal) | $A^*A=AA^*$ | 정규직교 고유기저가 존재한다. 고윳값은 일반적으로 복소수다. |

1. 에르미트행렬의 고윳값은 실수다

$A^*=A$이고 $Av=\lambda v$인 비영벡터 $v$를 택한다. $v^*Av$는 스칼라이므로, 켤레를 취하는 것과 켤레전치를 취하는 것이 같다. 따라서

$$
\overline{v^*Av}=(v^*Av)^*=v^*A^*v=v^*Av.
$$

자신의 켤레와 같은 복소수는 실수이므로 $v^*Av\in\mathbb R$이다. 또한 $Av=\lambda v$를 대입하면

$$
v^*Av=v^*(\lambda v)=\lambda v^*v=\lambda\|v\|^2.
$$

$v\ne0$이므로 $\|v\|^2>0$이다. 따라서 $\lambda=(v^*Av)/\|v\|^2\in\mathbb R$이다. 이후 정부호 판정에서는 이 실수 고윳값들의 **부호**를 이용한다.

2. 반에르미트행렬의 고윳값은 실수부가 $0$이다

$A^*=-A$이면 같은 계산으로 $\overline{v^*Av}=-v^*Av$이다. 여기에 $v^*Av=\lambda\|v\|^2$를 대입하면

$$
\overline{\lambda}\|v\|^2=-\lambda\|v\|^2.
$$

따라서 $\overline\lambda=-\lambda$이고, $\lambda+\overline\lambda=2\text{Re}\lambda$이므로 $\text{Re}\lambda=0$이다. 여기에는 $\lambda=0$도 포함된다.

또한 $(iA)^*=-iA^*=iA$이므로 $iA$는 에르미트행렬이다. 따라서 반에르미트행렬의 고유값 문제를 에르미트 문제로 바꿀 수 있다. 실제로 $Av=\lambda v$이면 $(iA)v=(i\lambda)v$이고, $\lambda\in i\mathbb R$이므로 $i\lambda$는 실수다.

3. 유니터리행렬의 고윳값은 절댓값이 $1$이다

정사각행렬에서 $A^*A=I$이면 $A$가 단사다. 실제로 $Ax=0$이면 $x=A^*Ax=0$이다. 따라서 $A$는 가역이고 $A^*=A^{-1}$이다. 이에 따라 $AA^*=I$도 성립한다.

모든 $x$에서 $\|Ax\|^2=x^*A^*Ax=\|x\|^2$이므로 유니터리행렬은 길이를 보존한다. 이를 고유벡터 $v$에 적용하면

$$
\|v\|^2=\|Av\|^2=\|\lambda v\|^2
=|\lambda|^2\|v\|^2.
$$

따라서 $|\lambda|=1$이다. 실수 유니터리행렬을 **직교행렬**이라 하며, 그 실수 고윳값은 $1$ 또는 $-1$이다. 비실수 고윳값은 실수 계수 특성다항식의 근이므로 켤레쌍으로 나타나며, 두 값 모두 단위원 위에 있다.

4. 세 종류의 행렬은 모두 정규다

에르미트행렬이면 $A^*A=AA^*=A^2$이다. 반에르미트행렬이면 $A^*A=AA^*=-A^2$이다. 유니터리행렬이면 $A^*A=AA^*=I$이다. 따라서 세 종류 모두 정규 조건 $A^*A=AA^*$를 만족한다.

예를 들어 $A=\text{diag}(2,i)$에서는 $A^*A=AA^*=\text{diag}(4,1)$이므로 $A$가 정규다. 이 행렬은 $A^*=\text{diag}(2,-i)\ne A$이고 $A^*A\ne I$이므로, 정규행렬의 범위가 에르미트행렬과 유니터리행렬보다 넓다는 것을 보여 준다.

## 5.5.2. 복소 스펙트럼 정리와 실대칭 스펙트럼 정리

행렬 $A$의 **스펙트럼** $\text{spec}_F(A)$는 체 $F$에 속하는 고윳값들의 집합이다. 스펙트럼을 집합으로 적으면 중복된 고윳값은 한 번만 적는다. 대각화에서 얻는 대각원소의 **목록**에는 대수적 중복도가 반영된다.

양자역학에서의 예로, 시간에 독립인 슈뢰딩거 방정식은 $H\psi=E\psi$라는 고유값 문제로 나타난다. 여기서 $H$는 해밀토니안이고, 고유상태 $\psi$에 대응하는 $E$가 에너지 준위다. 통상적인 슈뢰딩거 모형에서 해밀토니안에는 라플라시안으로 나타나는 운동에너지 항과 퍼텐셜 항이 함께 들어간다. 이 절의 정리는 유한차원 행렬에 관한 것이다.

### 보조정리. 정규행렬과 수반의 고유벡터

$A$가 정규이고 $Av=\lambda v$이면 $A^*v=\overline\lambda v$이다.

**증명.** $B=A-\lambda I$로 두면 $B^*=A^*-\overline\lambda I$이다. 두 곱을 전개하면

$$
\begin{aligned}
B^*B&=A^*A-\lambda A^*-\overline\lambda A+|\lambda|^2I,\\
BB^*&=AA^*-\overline\lambda A-\lambda A^*+|\lambda|^2I.
\end{aligned}
$$

$A^*A=AA^*$이므로 $B^*B=BB^*$이다. 따라서 모든 $x$에 대해

$$
\|Bx\|^2=x^*B^*Bx=x^*BB^*x=\|B^*x\|^2.
$$

$Av=\lambda v$이므로 $Bv=0$이다. 위 등식에 $x=v$를 대입하면 $\|B^*v\|^2=0$이어서 $B^*v=0$이다. 따라서 $A^*v=\overline\lambda v$이다. $\square$

### 정리 5.10. 복소 스펙트럼 정리
TODO: 스펙트럼정리 복습, 닮음, 행렬 동치, 합동은 각각 무엇을 보존하는가?

$A\in\mathbb C^{n\times n}$에 대해 다음 조건은 동치다.

1. $A$는 정규행렬이다.
2. $\mathbb C^n$에 $A$의 정규직교 고유기저가 존재한다.
3. 어떤 유니터리행렬 $Q$와 대각행렬 $D$에 대해 $Q^*AQ=D$이다.

조건 3을 $A=QDQ^*$로도 쓸 수 있다. 추상적인 복소 유한차원 내적공간에서는 같은 정리를 **정규 선형사상이 정규직교 고유기저를 갖는다**고 진술한다. $QDQ^*$는 정규직교기저에서 얻는 행렬 표현이다.

**증명.**

**(1) $\Rightarrow$ (2).** 차원 $n$에 대해 귀납한다. $n=1$이면 모든 비영벡터가 고유벡터이므로 단위벡터 하나를 고르면 된다.

$n\ge2$라고 하자. 복소수에서 특성다항식은 근 $\lambda$를 갖는다. 대응하는 비영 고유벡터를 정규화하여 단위벡터 $q$를 얻으면 $Aq=\lambda q$이다. 보조정리에 의해 $A^*q=\overline\lambda q$도 성립한다.

이제 $W=q^\perp=\{x:q^*x=0\}$라 하자. $x\in W$이면

$$
\begin{aligned}
q^*Ax&=(A^*q)^*x=(\overline\lambda q)^*x=\lambda q^*x=0,\\
q^*A^*x&=(Aq)^*x=(\lambda q)^*x=\overline\lambda q^*x=0.
\end{aligned}
$$

따라서 $Ax$와 $A^*x$가 모두 $W$에 속한다. **이 두 포함관계가 있어야** $A$와 $A^*$를 각각 $W$에서 $W$로 가는 사상으로 제한할 수 있다.

$T=A|_W:W\to W$라 하자. 모든 $x,y\in W$에 대해 $\langle Tx,y\rangle=\langle x,A^*y\rangle$이고 $A^*y\in W$이므로, $W$ 위에서 $T$의 수반은 $T^*=A^*|_W$이다. 이제 $x\in W$에서

$$
T^*Tx=A^*Ax=AA^*x=TT^*x
$$

이므로 $T$도 정규다. $\dim W=n-1$이므로 귀납가정에 의해 $W$에는 $T$의 정규직교 고유기저가 존재한다. $T$는 $W$에서 $A$와 같은 작용을 하므로 이 기저벡터들은 $A$의 고유벡터이기도 하다. 여기에 $W$와 직교하는 단위 고유벡터 $q$를 붙이면 $\mathbb C^n=\text{span}(q)\oplus_\perp W$의 정규직교 고유기저를 얻는다.

**(2) $\Rightarrow$ (3).** 정규직교 고유기저를 $(q_1,\ldots,q_n)$이라 하고 $Aq_j=\lambda_jq_j$라 하자. $Q=[q_1\ \cdots\ q_n]$과 $D=\text{diag}(\lambda_1,\ldots,\lambda_n)$을 만들면, 열별로 $AQ=QD$이다. $Q$의 열들이 정규직교하므로 $Q^*Q=I$이고, 따라서 $Q^*AQ=D$이다.

**(3) $\Rightarrow$ (1).** $A=QDQ^*$이면 $A^*=QD^*Q^*$이다. $D$와 $D^*$는 모두 대각행렬이므로 교환한다. 따라서

$$
A^*A=QD^*DQ^*=QDD^*Q^*=AA^*.
$$

그러므로 $A$는 정규다. $\square$

### 따름정리. 실대칭행렬의 직교 대각화

실수행렬 $A\in\mathbb R^{n\times n}$가 대칭일 필요충분조건은 어떤 **실수 직교행렬** $Q$와 **실수 대각행렬** $D$에 대해 $Q^TAQ=D$인 것이다.

**증명.** $A=A^T$라 하자. 같은 행렬을 $\mathbb C^n$에 작용시키면 $A^*=A$이므로 에르미트행렬이다. 따라서 복소수에서 고윳값이 존재하고, 그 고윳값 $\lambda$는 실수다.

복소 고유벡터 $v$를 $v=a+ib$ ($a,b\in\mathbb R^n$)로 쓴다. $A$와 $\lambda$가 실수이므로 $Av=\lambda v$에서 실수부와 허수부를 비교하면

$$
Aa=\lambda a,\qquad Ab=\lambda b
$$

이다. $v\ne0$이므로 $a,b$ 중 적어도 하나는 비영이다. 이를 정규화하여 실수 단위 고유벡터 $q$를 얻는다.

이제 실수 공간에서 $W=q^\perp$를 취한다. $x\in W$이면 $q^TAx=(Aq)^Tx=\lambda q^Tx=0$이므로 $Ax\in W$이다. 또한 $x,y\in W$에 대해 $\langle Ax,y\rangle=\langle x,Ay\rangle$이므로 $W$에 대한 제한도 대칭이다. 차원 $1$을 기저로 하는 귀납법을 적용하면 $W$의 실수 정규직교 고유기저를 얻는다. 여기에 $q$를 붙여 $A$의 실수 정규직교 고유기저를 구성한다. 이 기저를 열로 모은 $Q$가 원하는 실수 직교행렬이다.

역으로 $A=QDQ^T$이고 $D$가 실수 대각행렬이면 $A^T=QD^TQ^T=QDQ^T=A$이다. $\square$

실수 정규행렬의 경우에는 체를 명시해야 한다. 예를 들어 회전행렬

$$
R=\begin{pmatrix}0&-1\\1&0\end{pmatrix}
$$

은 직교행렬이므로 정규이고, 복소 고윳값은 $i,-i$이다. 따라서 복소수 위에서는 유니터리 대각화되지만, 실수 고유벡터가 없으므로 실수 위에서는 대각화할 수 없다.

TODO: QR, Cholesky, SVD는 언제 쓰는가?

### 서로 다른 고유공간의 직교성과 고유기저 계산

정규행렬 $A$에서 $Au=\lambda u$, $Av=\mu v$라고 하자. 보조정리에 의해 $A^*u=\overline\lambda u$이므로

$$
\mu u^*v=u^*Av=(A^*u)^*v
=(\overline\lambda u)^*v=\lambda u^*v.
$$

따라서 $(\mu-\lambda)u^*v=0$이며, $\lambda\ne\mu$이면 $u^*v=0$이다. 즉, **서로 다른 고윳값에 대응하는 고유공간은 서로 직교한다.**

계산할 때는 각 고윳값 $\lambda$에 대해 $(A-\lambda I)x=0$을 풀어 $E_\lambda(A)$의 기저를 구한다. 고유공간의 차원이 $2$ 이상이면 그 공간 안에서 Gram–Schmidt를 적용한다. 이 과정에서 새 벡터는 같은 고유공간 안의 벡터들의 선형결합이므로 여전히 $E_\lambda(A)$에 속한다. 이렇게 얻은 정규직교기저들을 이어 붙이면, 서로 다른 고유공간 사이에도 직교성이 성립하므로 전체 정규직교 고유기저를 얻는다.

**응용. 대각화에서 행렬의 성질을 읽는 법**

정규행렬 $A=QDQ^*$에서 $A^*=QD^*Q^*$, $A^*A=QD^*DQ^*$이다. 따라서 **정규행렬이라는 가정 아래** 다음 역방향도 성립한다.

- 모든 고윳값이 실수이면 $D^*=D$이므로 $A$는 에르미트행렬이다.
- 모든 고윳값의 실수부가 $0$이면 $D^*=-D$이므로 $A$는 반에르미트행렬이다.
- 모든 고윳값의 절댓값이 $1$이면 $D^*D=I$이므로 $A$는 유니터리행렬이다.

정규성의 역할은 $A=\begin{pmatrix}1&1\\0&1\end{pmatrix}$에서 확인할 수 있다. 이 행렬의 고윳값은 모두 $1$이지만 $A^*A\ne AA^*$이고, 에르미트행렬 조건과 유니터리행렬 조건도 모두 위배한다.

마지막으로 $Q$의 열을 $q_i$라 하면, $Q^*x$의 $i$번째 좌표는 $q_i^*x$이다. 따라서 $A=QDQ^*$의 작용은

$$
Ax=\sum_{i=1}^n\lambda_i(q_i^*x)q_i
$$

로 쓸 수 있다. 먼저 $x$의 고유기저 좌표를 구하고, 각 좌표에 대응하는 고윳값을 곱한 뒤 벡터를 복원하는 식이다. 같은 $\lambda$에 해당하는 항을 모으면 $Ax=\sum_\lambda\lambda P_\lambda x$이고, $P_\lambda$는 $E_\lambda(A)$로의 정사영이다. 특히 $A$가 에르미트행렬이면

$$
x^*Ax=\sum_{i=1}^n\lambda_i|q_i^*x|^2.
$$

이 식이 06에서 쓰는 **정부호 판정과 Sylvester 관성법칙**의 출발점이다. 양의 고윳값 방향만 남기면 비영벡터에서 이차형식이 양수이고, 그 방향의 좌표가 모두 $0$이면 이차형식은 $0$ 이하이다.

**예제 5.6 (실대칭).** $A=\begin{pmatrix}1&2\\2&1\end{pmatrix}$에서 $\chi_A(t)=(t-3)(t+1)$이다. $(A-3I)x=0$은 $x_1=x_2$, $(A+I)x=0$은 $x_1=-x_2$를 준다. 따라서

$$Q=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix},\qquad Q^TAQ=\text{diag}(3,-1).$$

$x=Qz$로 치환하면 $x^TAx=3z_1^2-z_2^2$이다. $z=e_1$과 $e_2$에서 부호가 서로 달라 이차형식은 부정치(indefinite)다.

**예제 5.7 (복소 에르미트).** $A=\begin{pmatrix}2&1+i\\1-i&3\end{pmatrix}$의 특성다항식은 $(t-2)(t-3)-2=(t-1)(t-4)$이다. $\lambda=1$에서는 $x_1+(1+i)x_2=0$, $\lambda=4$에서는 $-2x_1+(1+i)x_2=0$이다. 각각 $v_1=(-(1+i),1)^T$, $v_4=(1+i,2)^T$를 얻는다. $v_1^*v_4=-2+2=0$, $\|v_1\|^2=3$, $\|v_4\|^2=6$이다. 따라서

$$
Q=\begin{pmatrix}-(1+i)/\sqrt3&(1+i)/\sqrt6\\1/\sqrt3&2/\sqrt6\end{pmatrix},\quad
Q^*Q=I,\quad Q^*AQ=\text{diag}(1,4).
$$

### 5.5.3. 스펙트럼 사영과 이차형식

정규행렬에서 각 고유공간으로의 정사영을 $P_\lambda$라 하면, 그 공간의 정규직교기저 $(q_j)_{\lambda_j=\lambda}$에 대해

$$
P_\lambda=\sum_{\lambda_j=\lambda}q_jq_j^*,\qquad
A=\sum_\lambda\lambda P_\lambda,\qquad
f(A)=\sum_\lambda f(\lambda)P_\lambda.
$$

첫 식은 04 §4.5.2의 정사영 공식이다. 둘째 식은 분해된 각 성분에 $A$가 $\lambda$를 곱한다는 사실에서 나온다. 셋째 식은 스펙트럼에서 정의된 함수 $f$를 행렬에 적용하는 식이며, 다항식과 지수의 경우 앞 절의 정의와 일치한다. 같은 고윳값의 고유기저를 바꾸어도 그 공간에 대한 정사영 $P_\lambda$는 유일하다.

에르미트행렬에서 $x=Qz$, $z=Q^*x$이면 $x^*Ax=\sum_i\lambda_i|z_i|^2$이고 $\|x\|=\|z\|$이다. 양의 정부호 $A\succ0$는 모든 $\lambda_i>0$, 양의 준정부호 $A\succeq0$는 모든 $\lambda_i\ge0$와 각각 동치다. 충분성은 합에서, 필요성은 $z=e_i$에서 확인한다. 양의 준정부호행렬은 영 고윳값을 가질 수 있으며, **특이할 때에만** 영 고윳값이 있다. 따라서 이 클래스에서 가역과 양의 정부호가 동치다. 모든 고윳값이 음수면 음의 정부호이고, 양수 및 음수가 모두 있으면 부정치다.

$A\succeq0$이면 $A^{1/2}=\sum_\lambda\sqrt\lambda P_\lambda$는 양의 준정부호이고 제곱이 $A$다. $A\succ0$이면 $\log A=\sum_\lambda\log\lambda P_\lambda$로 실수 고윳값을 갖는 로그를 정의할 수 있다. 공분산행렬 $\Sigma$에서 단위 고유벡터 $q_i$ 방향의 분산은 $q_i^*\Sigma q_i=\lambda_i$이다. 이 관계가 08의 PCA로 이어진다.

**Gram 인수와 주행렬식.** $A=Q\Lambda Q^*\succeq0$에서 $G=\Lambda^{1/2}Q^*$로 두면 $G^*G=Q\Lambda Q^*=A$이다. $A\succ0$이면 $G$는 최대 열계수다. 반대로 $A=G^*G$이고 $G$가 최대 열계수이면 $x\ne0$일 때 $x^*Ax=\|Gx\|^2>0$이다. 주행렬식 판정의 정확한 조건은 06 §6.1에서 다룬다. 양의 정부호의 경우 선도 주행렬식이 모두 양수여야 하고, 양의 준정부호의 경우 모든 주행렬식이 음이 아니어야 한다.

**Rayleigh 몫.** 자기수반행렬에서 $x\ne0$, $z=Q^*x$에 대해

$$
\frac{x^*Ax}{x^*x}=\sum_i \lambda_i\frac{|z_i|^2}{\sum_j|z_j|^2}.
$$

오른쪽은 고윳값의 가중평균이다. 따라서 가능한 최솟값과 최댓값은 $\lambda_{\min}$과 $\lambda_{\max}$이며 대응 고유벡터에서 달성된다. 최댓값을 달성하려면 $\lambda_i<\lambda_{\max}$인 모든 좌표의 가중치가 0이어야 하므로, 달성 벡터는 최대 고윳값의 고유공간에 속한다.

정규행렬에서 $A^*A=Q\text{diag}(|\lambda_i|^2)Q^*$이므로 $\|A\|_{\mathrm F}^2=\text{tr}(A^*A)=\sum_i|\lambda_i|^2$이다. 임의의 직사각행렬에서 이 대각합은 특잇값 제곱의 합이다. 이는 특잇값을 $A^*A$ 고윳값의 음이 아닌 제곱근으로 정의하기 때문이다. 일반 정사각행렬에서 고윳값 절댓값 제곱의 합은 다른 값일 수 있다. 예를 들어 $N=\begin{pmatrix}0&1\\0&0\end{pmatrix}$은 고윳값이 모두 0이고 $\text{tr}(N^*N)=1$이다. 또한 $r(N)=1$이므로 계수가 비영 고윳값의 수와 같다는 결론은 일반적으로 성립하지 않는다. 대각화 가능한 행렬에서는 대각행렬의 비영 대각원소 수와 계수가 같아 그 결론이 성립한다.

**개별 성분과 모든 성분의 합**

실대칭행렬에서 $q_1,\ldots,q_n$이 정규직교 고유기저이고 $Aq_k=\lambda_kq_k$라 하면

$$
A=QDQ^T=\sum_{k=1}^n\lambda_k q_kq_k^T.
$$

$(q_k)_i$를 $q_k$의 $i$번째 좌표라 하면, **원래 행렬의 $(i,j)$ 성분**은

$$
a_{ij}=\sum_{k=1}^n\lambda_k(q_k)_i(q_k)_j
$$

이다. 이제 $\mathbf1=(1,\ldots,1)^T$라 하자. $A\mathbf1$의 $i$번째 성분은 $A$의 $i$번째 행의 합이다. 이 벡터에 왼쪽에서 $\mathbf1^T$를 곱하면 모든 행합을 더하게 된다. 따라서

$$
\begin{aligned}
\sum_{i=1}^n\sum_{j=1}^n a_{ij}
&=\mathbf1^T A\mathbf1\\
&=\sum_{k=1}^n\lambda_k
  (\mathbf1^Tq_k)(q_k^T\mathbf1)\\
&=\sum_{k=1}^n\lambda_k
  \left(\sum_{i=1}^n(q_k)_i\right)^2.
\end{aligned}
$$

즉, **각 고윳값에 $\mathbf1$ 방향과 그 고유벡터가 얼마나 겹치는지를 반영한 가중치가 붙는다.** §5.5.3의 기존 사영 표기를 사용하면, 같은 고윳값에 해당하는 항을 묶어 실대칭행렬과 복소 정규행렬 모두에서 다음과 같이 쓸 수 있다.

$$
\mathbf1^*A\mathbf1
=
\sum_{\lambda}\lambda\,\|P_\lambda\mathbf1\|^2.
$$

여기서 $P_\lambda$는 $E_\lambda(A)$로의 **정사영**이다. 따라서 중복 고윳값이 있더라도 그 고유공간 안에서 어떤 정규직교기저를 택하든 결과는 같다. 일반 대각화 가능 행렬에는 $\mathbf1^T P D P^{-1}\mathbf1$을 사용한다. 위의 노름 제곱 공식은 고유공간별 사영이 정사영이라는 성질을 사용한다.

**예제: 대각합과 전체 성분합 비교**

$$
A=\begin{pmatrix}2&0\\0&0\end{pmatrix},
\qquad
B=\begin{pmatrix}1&1\\1&1\end{pmatrix}.
$$

두 행렬의 고윳값은 모두 $2,0$이고 대각합도 $2$다. 전체 성분합은 $A$에서 $2$, $B$에서 $4$이다. $A$에서 고윳값 $2$의 단위 고유벡터는 $(1,0)^T$이므로 가중치는 $1$이다. $B$에서는 $(1,1)^T/\sqrt2$이므로 가중치는 $2$이다. 따라서 전체 성분합 공식은 각각 $2\cdot1=2$, $2\cdot2=4$를 준다.

### 5.5.4. 스펙트럼 사영과 행렬의 분해

행렬 $A\in F^{n\times n}$이 체 $F$에서 대각화 가능하다고 하자. 서로 다른 고윳값을 $\lambda_1,\ldots,\lambda_s$라 하고, 각 고윳값의 고유공간을 $E_{\lambda_i}(A)=\ker(A-\lambda_i I)$로 쓴다. 대각화 가능성에 의해 이 고유공간들은 전체 공간의 직합을 이룬다.

$$
F^n=E_{\lambda_1}(A)\oplus\cdots\oplus E_{\lambda_s}(A).
$$

따라서 임의의 벡터 $x\in F^n$은 $x=x_1+\cdots+x_s$로 유일하게 표현된다. 여기서 $x_i\in E_{\lambda_i}(A)$이다.

**정의 (스펙트럼 사영).** 위 분해에서 $\lambda_i$에 해당하는 성분을 꺼내는 선형사상

$$
P_{\lambda_i}x=x_i
$$

를 $\lambda_i$에 대한 **스펙트럼 사영**이라 한다. 같은 기호로 그 사상의 표현행렬도 나타낸다. 이름에서 **스펙트럼**은 어느 고윳값의 성분을 고르는지를 뜻한다. **사영**은 한 번 꺼낸 성분에 같은 사상을 다시 적용해도 그대로라는 성질을 뜻한다. 실제로 $x_i$는 이미 $E_{\lambda_i}(A)$에 있으므로 $P_{\lambda_i}x_i=x_i$이며, 따라서 $P_{\lambda_i}^2=P_{\lambda_i}$이다.

#### 스펙트럼 사영으로 $A$를 분해하기

각 $x_i$가 $\lambda_i$의 고유공간에 속하므로 $Ax_i=\lambda_i x_i$이다. 따라서 모든 $x\in F^n$에 대해

$$
Ax=A(x_1+\cdots+x_s)
=\sum_{i=1}^s\lambda_i x_i
=\sum_{i=1}^s\lambda_iP_{\lambda_i}x.
$$

양변이 모든 $x$에서 같은 값을 내므로 다음 행렬 등식이 성립한다.

$$
\boxed{A=\sum_{i=1}^s\lambda_iP_{\lambda_i}.}
$$

즉, $A$의 작용은 **고유공간별로 벡터를 분해하고, 각 성분에 해당 고윳값을 곱한 뒤 다시 더하는 것**이다. 같은 이유로 $\sum_i P_{\lambda_i}=I$이다. 또 $i\ne j$이면 $P_{\lambda_j}x$는 $E_{\lambda_j}(A)$에 있으므로 그 벡터의 $\lambda_i$ 성분은 $0$이다. 따라서 $P_{\lambda_i}P_{\lambda_j}=0$이다.

#### 계산법 1. 고윳값을 이용한 다항식 공식

§5.3.3의 Lagrange 다항식 공식을 사용하면 고윳값과 행렬 $A$로부터 사영행렬을 직접 구할 수 있다.

$$
P_{\lambda_i}
=
\prod_{\substack{1\le j\le s\\j\ne i}}
\frac{A-\lambda_j I}{\lambda_i-\lambda_j}.
$$

이 식에서 곱은 $\lambda_i$를 제외한 **서로 다른 고윳값**에 대해 취한다. 공식이 성분을 꺼내는 이유는 각 인수의 작용을 보면 알 수 있다. $v\in E_{\lambda_i}(A)$이면 $(A-\lambda_j I)v=(\lambda_i-\lambda_j)v$이므로 모든 인수가 $v$를 그대로 둔다. 반면 $v\in E_{\lambda_k}(A)$이고 $k\ne i$이면, 곱에 포함된 $A-\lambda_k I$가 $v$를 $0$으로 보낸다. 따라서 이 곱은 $E_{\lambda_i}(A)$에서는 항등사상으로, 다른 고유공간에서는 영사상으로 작용한다.

**예제 1. 비대칭행렬의 스펙트럼 사영.** 다음 행렬의 스펙트럼 사영행렬을 구하고 $A$를 분해하라.

$$
A=\begin{pmatrix}2&1\\0&3\end{pmatrix}.
$$

**풀이.** $A$는 상삼각행렬이므로 고윳값은 $2,3$이다. $(A-2I)v=0$과 $(A-3I)v=0$을 각각 풀면

$$
E_2(A)=\operatorname{span}\left\{\begin{pmatrix}1\\0\end{pmatrix}\right\},
\qquad
E_3(A)=\operatorname{span}\left\{\begin{pmatrix}1\\1\end{pmatrix}\right\}
$$

이다. 두 생성벡터는 독립이므로 $\mathbb R^2=E_2(A)\oplus E_3(A)$이다. 다항식 공식을 적용하면

$$
P_2=\frac{A-3I}{2-3}
=\begin{pmatrix}1&-1\\0&0\end{pmatrix},
\qquad
P_3=\frac{A-2I}{3-2}
=\begin{pmatrix}0&1\\0&1\end{pmatrix}.
$$

이 행렬들이 꺼내는 성분은 다음 분해에서 직접 확인할 수 있다.

$$
\begin{pmatrix}x\\y\end{pmatrix}
=
\underbrace{\begin{pmatrix}x-y\\0\end{pmatrix}}_{\displaystyle P_2(x,y)^T\in E_2(A)}
+
\underbrace{\begin{pmatrix}y\\y\end{pmatrix}}_{\displaystyle P_3(x,y)^T\in E_3(A)}.
$$

예를 들어 $P_2(0,1)^T=(-1,0)^T$이다. 한편 $(0,1)^T$를 $E_2(A)$에 **정사영**하면 $(0,0)^T$이다. 두 결과가 다른 이유는 $P_2$가 $E_3(A)$ 방향의 성분을 제거하는 데 비해, 정사영은 $E_2(A)^\perp$ 방향의 성분을 제거하기 때문이다. 마지막으로 가중합을 계산하면

$$
2P_2+3P_3
=
\begin{pmatrix}2&-2\\0&0\end{pmatrix}
+
\begin{pmatrix}0&3\\0&3\end{pmatrix}
=
\begin{pmatrix}2&1\\0&3\end{pmatrix}
=A.
$$

#### 계산법 2. 정규행렬의 정규직교 고유기저를 이용한 공식

복소 정규행렬 또는 실대칭행렬에서는 서로 다른 고윳값의 고유공간이 서로 직교한다. 따라서 $x=\sum_i x_i$에서 $x-x_i=\sum_{j\ne i}x_j$는 $E_{\lambda_i}(A)$에 직교한다. $x_i$는 $E_{\lambda_i}(A)$에 속하고 $x-x_i$는 그 공간에 직교하므로, $x_i=P_{\lambda_i}x$는 그 공간으로의 **정사영**이다.

$E_\lambda(A)$의 정규직교기저를 $q_1,\ldots,q_r$라 하고 $Q_\lambda=[q_1\ \cdots\ q_r]$라 하면, 정사영 공식에 의해

$$
P_\lambda x=\sum_{j=1}^r q_j(q_j^*x),
\qquad
\boxed{P_\lambda=Q_\lambda Q_\lambda^*=\sum_{j=1}^r q_jq_j^*.}
$$

실수에서는 $q_j^*=q_j^T$이다. 여기서 $q_j^*x$는 **스칼라 좌표**이고, $q_j(q_j^*x)$는 그 좌표에 해당하는 **벡터 성분**이다. 중복 고윳값이 있어도 고윳값 하나당 사영행렬은 하나다. 해당 고유공간의 정규직교기저가 여러 벡터로 이루어지면, 각 기저벡터 방향으로의 사영을 모두 더한다.

**예제 2. 중복 고윳값을 갖는 실대칭행렬의 스펙트럼 사영.** 다음 행렬의 각 고유공간으로의 정사영행렬을 구하고 $A$를 분해하라.

$$
A=\begin{pmatrix}
3&1&0\\
1&3&0\\
0&0&2
\end{pmatrix}.
$$

**풀이.** 특성다항식은

$$
\chi_A(t)
=(t-2)\bigl((t-3)^2-1\bigr)
=(t-4)(t-2)^2
$$

이다. $(A-4I)v=0$을 풀면 첫 두 좌표는 같고 세 번째 좌표는 $0$이다. $(A-2I)v=0$을 풀면 첫 두 좌표의 합이 $0$이고 세 번째 좌표는 자유롭다. 따라서 각 고유공간의 정규직교기저를 다음과 같이 고를 수 있다.

$$
E_4(A):\quad q_1=\frac1{\sqrt2}\begin{pmatrix}1\\1\\0\end{pmatrix},
\qquad
E_2(A):\quad q_2=\frac1{\sqrt2}\begin{pmatrix}1\\-1\\0\end{pmatrix},
\quad q_3=\begin{pmatrix}0\\0\\1\end{pmatrix}.
$$

그러므로

$$
P_4=q_1q_1^T
=\frac12\begin{pmatrix}1&1&0\\1&1&0\\0&0&0\end{pmatrix},
\qquad
P_2=q_2q_2^T+q_3q_3^T
=\frac12\begin{pmatrix}1&-1&0\\-1&1&0\\0&0&2\end{pmatrix}.
$$

$P_2$는 고윳값 $2$에 대응하는 두 기저 방향을 모두 포함한다. 두 사영에 각각 대응하는 고윳값을 곱해 더하면 원래 행렬이 복원된다.

$$
4P_4+2P_2
=
\begin{pmatrix}2&2&0\\2&2&0\\0&0&0\end{pmatrix}
+
\begin{pmatrix}1&-1&0\\-1&1&0\\0&0&2\end{pmatrix}
=
\begin{pmatrix}3&1&0\\1&3&0\\0&0&2\end{pmatrix}
=A.
$$

다항식 공식으로도 $P_4=(A-2I)/2$, $P_2=(4I-A)/2$를 얻는다. 두 계산법이 같은 결과를 주는 이유는 둘 다 각 고유공간에서 같은 방식으로 작용하기 때문이다.

**이차형식과의 연결.** 실대칭행렬이나 에르미트행렬에서는 $P_\lambda^*=P_\lambda$이고 $P_\lambda^2=P_\lambda$이므로 $x^*P_\lambda x=\|P_\lambda x\|^2$이다. 따라서 스펙트럼 분해에 $x^*$와 $x$를 양쪽에서 곱하면

$$
x^*Ax=\sum_\lambda\lambda\,\|P_\lambda x\|^2
$$

를 얻는다. 이 식은 **각 고유공간 성분의 길이 제곱에 해당 고윳값을 곱한 합**으로 이차형식을 계산한다는 뜻이다. 이 표현에서 정부호 판정과 Rayleigh 몫의 고윳값 하계가 이어진다.

## 5.6. 행렬 연산과 고윳값 계산

### 5.6.1. 이동, 거듭제곱, 역행렬과 대각합

$\lambda_1,\ldots,\lambda_n$을 복소수에서 대수적 중복도까지 포함한 $A$의 고윳값 목록으로 둔다. 실수행렬에서는 §5.0과 같이 복소수체로 확장한다.

| 행렬 | 고윳값 목록 | 조건 |
|---|---|---|
| $aA+bI$ | $a\lambda_i+b$ | $a,b$는 스칼라다. |
| $A^k$ | $\lambda_i^k$ | $k\ge1$인 정수다. |
| $A^{-1}$ | $\lambda_i^{-1}$ | $A$가 가역이다. |
| $p(A)$ | $p(\lambda_i)$ | $p$는 다항식이다. |
| $e^{tA}$ | $e^{t\lambda_i}$ | $t$는 스칼라다. |
| $A^T$ | $\lambda_i$ | 실수·복소수 행렬 모두 성립한다. |
| $A^*$ | $\bar\lambda_i$ | 실수·복소수 행렬 모두 성립한다. |

**증명.** $A$를 복소수에서 위삼각행렬 $U$와 닮게 놓으면 대각이 $\lambda_i$다. 다항식과 지수는 닮음변환과 교환한다. 삼각행렬들의 곱의 대각은 대응하는 대각원소의 곱이므로 $p(U)$와 $e^{tU}$의 대각은 각각 $p(\lambda_i)$와 $e^{t\lambda_i}$이다. $U$가 가역이면 역행렬도 위삼각이고 $UU^{-1}=I$의 대각을 읽으면 역수가 나온다. 전치는 $\chi_{A^T}=\chi_A$에 의해 고윳값 목록을 보존하며, 켤레는 $\chi_{\bar A}(t)=\overline{\chi_A(\bar t)}$에 의해 근을 각각 켤레로 보낸다. 따라서 켤레전치의 목록도 얻는다. $\square$

이때 서로 다른 두 고윳값이 같은 값으로 사상되면 그 대수적 중복도는 더해진다. 예를 들어 $A=\text{diag}(1,-1)$이면 $A^2=I$이고 고윳값 $1$의 대수적 중복도는 $2$다. §5.1.1과 결합하면

$$
\boxed{
\text{tr}(p(A))=\sum_i p(\lambda_i),\qquad
\det(p(A))=\prod_i p(\lambda_i),\qquad
\text{tr}(A^{-1})=\sum_i\frac1{\lambda_i}\quad(A\text{ 가역})
}
$$

을 얻는다. 예를 들어 §5.1.1의 행렬에서 $\text{tr}(A^2)=4+4+1=9$, $\text{tr}(A^{-1})=1/2+1/2-1=0$, $\det(A+I)=3\cdot3\cdot0=0$이다.

자주 쓰는 계산식은 다음과 같다. 첫째 식은 제곱의 대각합과 Frobenius 노름 제곱이 어떤 조건에서 일치하는지 보여 준다.

$$
\boxed{
\begin{aligned}
\text{tr}(A^TA)&=\text{tr}(A^2)=\sum_i\lambda_i^2 &&(A\text{ 실대칭}),\\
\text{tr}(A^*A)&=\sum_i|\lambda_i|^2 &&(A\text{ 정규}),\\
r(A)&=\#\{i:\lambda_i\ne0\} &&(A\text{ 대각화 가능}).
\end{aligned}
}
$$

여기서 $\#S$는 유한집합 $S$의 원소 개수다. 일반 행렬에서 $0$의 대수적 중복도를 $a_0$라 하면 $n-r(A)=\dim\ker A\le a_0$이므로 $r(A)\ge n-a_0$이다. $0$이 고윳값이 아니면 $a_0=0$으로 둔다. 등호는 영 고윳값에 해당하는 Jordan 블록들이 모두 크기 $1$일 때 성립한다. 비영 고윳값에 해당하는 블록의 크기는 이 등호에 영향을 주지 않는다.

### 5.6.2. 두 행렬의 합과 곱

같은 비영벡터 $v$에 대해 $Av=\lambda v$, $Bv=\mu v$이면

$$
(A+B)v=(\lambda+\mu)v,\qquad ABv=\lambda\mu v.
$$

항등식은 각각 덧셈을 전개하고 $A(Bv)=A(\mu v)$를 계산하여 얻는다. 공통 고유기저가 있으면 각 기저벡터에서 이 식이 성립하므로 합과 곱의 전체 고윳값 목록을 구할 수 있다. 예를 들어 두 실대칭행렬이 교환하면 §5.7.1에 따라 공통 고유기저가 존재한다.

**반례.** $A=\begin{pmatrix}0&1\\0&0\end{pmatrix}$, $B=\begin{pmatrix}0&0\\1&0\end{pmatrix}$은 각각 고윳값이 $(0,0)$이다. 그러나

$$
A+B=\begin{pmatrix}0&1\\1&0\end{pmatrix},\qquad AB=\begin{pmatrix}1&0\\0&0\end{pmatrix}
$$

의 고윳값은 각각 $(1,-1)$과 $(1,0)$이다. 따라서 각 행렬의 고윳값 목록만으로는 일반적으로 합과 곱의 고윳값 목록을 결정할 수 없다. 한편 대각합과 행렬식에는 각각 $\text{tr}(A+B)=\text{tr}A+\text{tr}B$, $\det(AB)=\det A\det B$가 항상 성립한다.

### 5.6.3. 직합, Kronecker 연산과 두 행렬곱의 고윳값

$A\in F^{m\times m}$, $B\in F^{n\times n}$이라 하자. 직합 $A\oplus B=\text{diag}(A,B)$에서는

$$\chi_{A\oplus B}(t)=\chi_A(t)\chi_B(t).$$

따라서 두 스펙트럼의 목록을 중복도까지 이어 붙인다. $Av=\lambda v$, $Bw=\mu w$이면 $(v,0)^T$에는 $\lambda$, $(0,w)^T$에는 $\mu$가 대응한다. $\lambda=\mu$인 경우에는 $(v,w)^T$에도 그 공통 고윳값이 대응한다.

Kronecker 곱 $A\otimes B=(a_{ij}B)_{ij}$에서는 블록별로 곱하면

$$
(A\otimes B)(v\otimes w)=Av\otimes Bw
=\lambda\mu(v\otimes w).
$$

$v,w$가 비영이면 어떤 성분의 곱이 비영이므로 $v\otimes w\ne0$이다. 대각화가 가능한 경우 두 고유기저의 Kronecker 곱으로 얻은 벡터들이 전체 기저다. 실제로 기저행렬 $P,Q$에 대해 $(P\otimes Q)^{-1}=P^{-1}\otimes Q^{-1}$이다.

일반 행렬의 대수적 중복도까지 확인하려면 복소수에서 각각 위삼각행렬 $U,V$와 닮음임을 5.9로부터 이용한다. $(P\otimes Q)^{-1}(A\otimes B)(P\otimes Q)=U\otimes V$이다. 블록 아래 삼각부는 0이고 대각 블록은 $u_{ii}V$이므로 전체가 위삼각이다. 따라서 대각을 읽으면 모든 $\lambda_i\mu_j$를 중복도까지 얻는다. 같은 기저변환을 Kronecker 합 $A\otimes I_n+I_m\otimes B$에 적용하면 $U\otimes I_n+I_m\otimes V$의 대각이 $\lambda_i+\mu_j$이다.

**예제 5.8.** $A=\text{diag}(1,2)$, $B=\text{diag}(3,4)$이다. 직합, Kronecker 곱, Kronecker 합의 대각은 각각 $(1,2,3,4)$, $(3,4,6,8)$, $(4,5,5,6)$이다. Kronecker 합에서 $5$가 두 번 나타나는 것은 $1+4=2+3$이기 때문이다.

**정리 5.11 ($AB$와 $BA$).** 이제 $A\in F^{m\times n}$, $B\in F^{n\times m}$으로 크기를 바꾸고 $n\ge m$이라 하자. 이때

$$\chi_{BA}(t)=t^{n-m}\chi_{AB}(t).$$

**증명.** 03 §10.2의 Sylvester 행렬식 항등식 $\det(I_n+UV)=\det(I_m+VU)$ ($U:n\times m$, $V:m\times n$)을 사용한다. $t\ne0$에서 $U=-t^{-1}B$, $V=A$를 대입하면

$$
\det(tI_n-BA)
=t^n\det(I_n-t^{-1}BA)
=t^n\det(I_m-t^{-1}AB)
=t^{n-m}\det(tI_m-AB).
$$

두 다항식은 무한히 많은 $t$에서 같으므로 동일하다. $\square$

따라서 비영 고윳값의 대수적 중복도가 같다. 또한 $\lambda\ne0$에서 $v\in E_\lambda(AB)$를 $Bv\in E_\lambda(BA)$로 보내는 사상의 역은 $w\mapsto\lambda^{-1}Aw$이다. 실제로 $\lambda^{-1}ABv=v$, $\lambda^{-1}BAw=w$이다. 따라서 기하적 중복도도 같다. 이 결론은 영 고윳값에는 적용할 수 없다. 예를 들어 $A=(1,0)$, $B=(2,1)^T$이면 $AB=(2)$, $BA=\begin{pmatrix}2&0\\1&0\end{pmatrix}$이다. 특성다항식은 각각 $t-2$와 $t(t-2)$이다. 크기가 같은 경우에도 $AB$와 $BA$는 닮음일 필요가 없다. $A=\text{diag}(1,0)$, $B=\begin{pmatrix}0&1\\0&0\end{pmatrix}$이면 $AB=B$이고 $BA=0$이라 두 계수가 다르다.
## 5.7. 동시 대각화와 일반화 고윳값 문제

행렬 $A_1,\ldots,A_k\in F^{n\times n}$을 **하나의 공통 기저**에서 모두 대각행렬로 표현할 수 있으면, 이 행렬들은 **동시 대각화 가능**하다고 한다. 즉, 하나의 가역행렬 $P$가 존재하여 모든 $i$에 대해

$$
P^{-1}A_iP=D_i
$$

가 대각행렬이면 된다.

$P=[p_1\ \cdots\ p_n]$이라 하자. 위 식을 $A_iP=PD_i$로 바꾸고 제 $j$열을 비교하면 $A_ip_j=(D_i)_{jj}p_j$이다. 따라서 **$P$의 각 열은 모든 $A_i$에 공통인 고유벡터**다. 같은 벡터 $p_j$에 대응하는 고윳값은 행렬마다 달라도 된다.

공통 기저를 정규직교기저로 택할 수 있으면 기저행렬 $Q$는 복소수에서 유니터리, 실수에서 직교행렬이다. 이때 $Q^{-1}=Q^*$이며, 실수에서는 $Q^*=Q^T$이다. 두 에르미트행렬 또는 두 실대칭행렬에서 이러한 공통 기저가 존재하는 조건은 다음과 같다.

### 5.7.1. 동일한 정규직교기저에 의한 동시 대각화

**정리 5.12 (동시 직교 대각화).** 두 에르미트행렬 $A,B$가 하나의 유니터리행렬 $Q$로 동시에 대각화될 필요충분조건은 $AB=BA$이다. $A,B$가 실대칭행렬이면 $Q$를 실수 직교행렬로 택할 수 있다.

**증명.** 먼저 $Q^*AQ=D_A$와 $Q^*BQ=D_B$가 모두 대각행렬이라고 하자. 대각행렬끼리는 교환하므로

$$
AB=QD_AD_BQ^*=QD_BD_AQ^*=BA.
$$

반대로 $AB=BA$라고 하자. $x\in E_\lambda(A)$이면 $Ax=\lambda x$이므로

$$
A(Bx)=B(Ax)=B(\lambda x)=\lambda Bx.
$$

따라서 $Bx\in E_\lambda(A)$이다. 즉, **$B$는 $A$의 각 고유공간을 그 공간 안으로 보낸다.** 그러므로 $B$의 작용을 $E_\lambda(A)$에 제한하여 그 공간 위의 선형사상으로 다룰 수 있다.

이 제한사상도 자기수반이다. 실제로 $u,v\in E_\lambda(A)$이면 $Bu,Bv$도 같은 공간에 속하고, 원래 공간의 내적을 그대로 사용하여

$$
\langle u,Bv\rangle=\langle Bu,v\rangle
$$

가 성립한다. 따라서 스펙트럼 정리에 의해 $E_\lambda(A)$ 안에서 $B$의 정규직교 고유기저를 고를 수 있다. 이 기저벡터들은 $E_\lambda(A)$에 속하므로 모두 $A$의 고유벡터이기도 하다.

마지막으로 $A$의 서로 다른 고유공간들은 서로 직교하고, 그 공간들의 합은 전체 공간이다. 따라서 각 고유공간에서 고른 기저를 이어 붙이면 $A,B$의 공통 정규직교 고유기저가 된다. 실대칭행렬의 경우에는 각 제한사상에 실대칭 스펙트럼 정리를 적용하여 실수 정규직교기저를 얻는다. $\square$

$E_\lambda(A)$가 1차원이면 그 공간을 보존하는 $B$는 그 위에서 자동으로 스칼라배로 작용한다. 차원이 2 이상이면 그 공간 안에서 $B$를 대각화하는 단계가 필요하다.

### 5.7.2. 합동과 양의 정부호 가중치

가역행렬 $P$에 대해 $C=P^*MP$이면 $M$과 $C$가 **합동**이라고 한다. 합동은 이차형식에서 변수의 좌표를 바꿀 때 나타난다. 기존 좌표 $x$와 새 좌표 $y$가 $x=Py$로 연결되면

$$
x^*Mx=(Py)^*M(Py)=y^*(P^*MP)y=y^*Cy.
$$

따라서 **같은 이차형식의 값을 기존 좌표에서는 $M$으로, 새 좌표에서는 $C$로 계산한다.** 실수에서는 $P^*=P^T$이다. 또한 실수행렬 $M$에 대해서는 $x^TMx$가 스칼라이므로 전치해도 값이 같고, 따라서

$$
x^TMx=x^TM^Tx=x^T\frac{M+M^T}{2}x
$$

이다. 즉, 실수 이차형식의 값은 $M$의 대칭부분으로 결정된다.

**정리 5.13 (합동에 의한 동시 대각화).** $A\succ0$이고 $B=B^*$라 하자. 그러면 가역행렬 $P$와 실수 대각행렬 $D$가 존재하여

$$
P^*AP=I,\qquad P^*BP=D
$$

가 성립한다.

**증명.** 먼저 양의 정부호 제곱근 $A^{1/2}$의 역행렬을 $A^{-1/2}$라 하자. 이를 사용하면 $A^{-1/2}AA^{-1/2}=I$이므로, $A^{-1/2}$를 통한 합동으로 $A$를 단위행렬로 바꿀 수 있다. 같은 합동을 $B$에 적용한 결과를

$$
C=A^{-1/2}BA^{-1/2}
$$

라 하자. $A^{-1/2}$와 $B$가 모두 자기수반이므로 $C^*=C$이다. 따라서 스펙트럼 정리에 의해 $Q^*CQ=D$인 유니터리행렬 $Q$와 실수 대각행렬 $D$가 존재한다. 이 두 번째 변환은 $Q^*IQ=I$이므로 앞서 얻은 단위행렬을 그대로 유지한다.

두 변환을 합쳐 $P=A^{-1/2}Q$로 두면

$$
\begin{aligned}
P^*AP&=Q^*A^{-1/2}AA^{-1/2}Q=Q^*IQ=I,\\
P^*BP&=Q^*A^{-1/2}BA^{-1/2}Q=Q^*CQ=D.
\end{aligned}
$$

실수행렬에서는 실수 직교행렬 $Q$를 택할 수 있으므로 $P$도 실수행렬로 얻어진다. $\square$

여기서 사용한 식은 $P^*AP$와 $P^*BP$이므로 정리 5.13은 **합동에 의한** 동시 대각화다. 정리 5.12의 공통 기저에 의한 대각화에서는 왼쪽 인수가 $P^{-1}$이었다. 정리 5.13에는 $AB=BA$라는 가정이 필요하지 않다.

#### 일반화 고윳값 문제와의 연결

$A$는 양의 정부호이고 $B$는 자기수반이라고 하자. 이 절의 **일반화 고윳값 문제**는 다음 식을 만족하는 스칼라 $\lambda$와 비영벡터 $v$를 찾는 문제다.

$$
Bv=\lambda Av,\qquad v\ne0.
$$

이때 $\lambda$를 **일반화 고윳값**, $v$를 이에 대응하는 **일반화 고유벡터**라 한다.

**원래 방정식을 보통의 고윳값 문제로 바꾼다.** $A\succ0$이므로 양의 정부호 제곱근 $A^{1/2}$이 가역이다. 따라서 새 변수 $q$를

$$
q=A^{1/2}v,\qquad v=A^{-1/2}q
$$

로 놓을 수 있다. 이 변수변환은 일대일이므로 $v\ne0$과 $q\ne0$은 동치다.

이제 원래 식 $Bv=\lambda Av$의 **양변에 왼쪽에서** $A^{-1/2}$를 곱한다. 오른쪽에서는 $A^{-1/2}A=A^{1/2}$이므로

$$
A^{-1/2}Bv
=\lambda A^{-1/2}Av
=\lambda A^{1/2}v
=\lambda q
$$

이다. 왼쪽에도 $v=A^{-1/2}q$를 대입하면

$$
A^{-1/2}Bv
=A^{-1/2}B(A^{-1/2}q)
=\underbrace{(A^{-1/2}BA^{-1/2})}_{C}\,q
$$

가 된다. **$A^{-1/2}Bv$와 $Cq$가 같은 이유가 바로 이 대입이다.** 따라서

$$
Bv=\lambda Av
\quad\Longleftrightarrow\quad
Cq=\lambda q,
\qquad
C=A^{-1/2}BA^{-1/2},\quad q=A^{1/2}v.
$$

위 계산은 모두 역으로 할 수 있다. 즉, $Cq=\lambda q$인 비영벡터 $q$를 구했다면 $v=A^{-1/2}q$로 돌려놓아 원래 방정식의 해를 얻는다. 이렇게 하면 두 행렬이 들어가는 문제를 **자기수반행렬 $C$ 하나의 고윳값 문제**로 풀 수 있다.

**정리 5.13에서 구한 $P$와 $D$는 무엇을 담는가?** $Q=[q_1\ \cdots\ q_n]$을 $C$의 정규직교 고유기저로 두고 $D=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$이라 하자. $P=A^{-1/2}Q$의 제 $i$열은 $v_i=A^{-1/2}q_i$이므로, 위 동치에 따라 $Bv_i=\lambda_iAv_i$이다. 이를 열별로 모으면

$$
BP=APD.
$$

같은 관계를 정리의 결론에서 직접 읽을 수도 있다. $P^*AP=I$와 $P^*BP=D$를 결합하면 $P^*BP=(P^*AP)D$이고, 왼쪽에서 $(P^*)^{-1}$을 곱하면 $BP=APD$이다. 따라서 **$D$의 제 $i$ 대각성분은 $P$의 제 $i$열에 대응하는 일반화 고윳값**이다.

또한 $P^*AP=I$의 $(i,j)$ 성분은 $v_i^*Av_j=\delta_{ij}$이다. 따라서 $v_1,\ldots,v_n$은 가중 내적 $\langle u,v\rangle_A=u^*Av$에서 정규직교한다. §5.4의 Jordan 사슬에서도 ‘일반화 고유벡터’라는 용어를 사용했지만, 이 절에서는 두 행렬의 방정식 $Bv=\lambda Av$에 대한 정의를 사용한다.

**행렬식으로 고윳값만 구하는 방법.** $(\lambda A-B)v=0$이 비영해를 가질 필요충분조건은 $\det(\lambda A-B)=0$이다. 이 조건과 $C$의 특성다항식은 다음과 같이 연결된다.

$$
\lambda A-B=A^{1/2}(\lambda I-C)A^{1/2},
\qquad
\det(\lambda A-B)=\det(A)\det(\lambda I-C).
$$

$\det(A)\ne0$이므로 두 다항식의 근은 일치한다. 따라서 $C$를 대각화하여 고윳값과 벡터를 함께 구할 수도 있고, 먼저 $\det(\lambda A-B)=0$을 풀어 $\lambda$를 구한 뒤 각 $\lambda$에 대해 $\ker(B-\lambda A)$를 계산할 수도 있다.


**예제 5.9.** $A=\text{diag}(1,2)$, $B=\begin{pmatrix}2&1\\1&2\end{pmatrix}$이다. $(AB)_{12}=1$, $(BA)_{12}=2$여서 5.12의 조건을 만족하지 않는다. 한편

$$
C=\begin{pmatrix}2&1/\sqrt2\\1/\sqrt2&1\end{pmatrix},\qquad
\chi_C(t)=t^2-3t+\tfrac32,\qquad \lambda_\pm=(3\pm\sqrt3)/2.
$$

$w_\pm=(1/\sqrt2,\lambda_\pm-2)^T$는 첫 행 방정식을 만족하며, 둘째 행은 $\chi_C(\lambda_\pm)=0$에 의해 성립한다. $w_+^Tw_-=1/2+(\lambda_+-2)(\lambda_--2)=0$이다. 따라서 $q_\pm=w_\pm/\|w_\pm\|$를 열로 갖는 $Q$와 $P=\text{diag}(1,1/\sqrt2)Q$에 대해 $P^TAP=I$, $P^TBP=\text{diag}(\lambda_+,\lambda_-)$이다.

**예제**
$A=\begin{pmatrix}1&1\\0&2\end{pmatrix}$, B가 $2\times 2$ 실수행렬이고, $AB=BA$를 만족한다. 특성다항식이 $t^2-1$인 $B$는 2개뿐이다. $B$는?

$A$의 고유벡터 기저를 구한 뒤, **같은 기저에서 $B$도 대각행렬이 된다**는 사실을 이용한다.

1. $A$를 대각화한다

$A=\begin{pmatrix}1&1\\0&2\end{pmatrix}$의 고윳값은 $1,2$이다. 각 고유공간의 기저벡터를 구하면

$$
v_1=\begin{pmatrix}1\\0\end{pmatrix},
\qquad
v_2=\begin{pmatrix}1\\1\end{pmatrix}
$$

이다. 따라서

$$
P=[v_1\ v_2]=\begin{pmatrix}1&1\\0&1\end{pmatrix},
\qquad
P^{-1}=\begin{pmatrix}1&-1\\0&1\end{pmatrix},
\qquad
P^{-1}AP=\begin{pmatrix}1&0\\0&2\end{pmatrix}.
$$

2. 같은 기저에서 $B$를 대각화한다

$Av_i=\lambda_i v_i$이고 $AB=BA$이므로

$$
(A-\lambda_i I)Bv_i=B(A-\lambda_i I)v_i=0.
$$

따라서 $Bv_i\in E_{\lambda_i}(A)$이다. **$A$의 두 고유공간은 각각 1차원**이므로 $Bv_1=\mu_1v_1$, $Bv_2=\mu_2v_2$인 실수 $\mu_1,\mu_2$가 존재한다. 즉, $P$의 열벡터들이 $A$와 $B$의 공통 고유기저이며,

$$
P^{-1}BP=\operatorname{diag}(\mu_1,\mu_2).
$$

$B$의 특성다항식이 $(t-1)(t+1)$이므로, $(\mu_1,\mu_2)$는 $(1,-1)$ 또는 $(-1,1)$이다. 이 순서는 **$A$의 고유벡터 $v_1,v_2$에 $B$의 고윳값을 어떻게 대응시키는지**를 나타낸다.

3. 표준기저에서 $B$를 복원한다

$$
B=P\begin{pmatrix}\mu_1&0\\0&\mu_2\end{pmatrix}P^{-1}
=\begin{pmatrix}\mu_1&\mu_2-\mu_1\\0&\mu_2\end{pmatrix}.
$$

따라서 가능한 두 행렬은

$$
\boxed{
B=\begin{pmatrix}1&-2\\0&-1\end{pmatrix}
\quad\text{또는}\quad
B=\begin{pmatrix}-1&2\\0&1\end{pmatrix}.
}
$$

두 후보 모두 $P$로 대각화하면 $P^{-1}AP$와 교환하므로 원래 좌표에서도 $AB=BA$를 만족한다. 두 대각성분은 $1,-1$이므로 특성다항식도 $t^2-1$이다.

### 5.7.3. 두 양의 준정부호행렬과 공통 핵

**정리 5.14.** $A,B\succeq0$이면 가역행렬 $P$가 존재하여 $P^*AP$와 $P^*BP$가 모두 대각행렬이다.

**증명.** $S=A+B$, $K=\ker S$라 하자. $Sx=0$이면 $x^*Ax+x^*Bx=0$이며 두 항이 모두 음이 아니므로 각각 0이다. $x^*Ax=\|A^{1/2}x\|^2$이므로 $A^{1/2}x=0$이고 $Ax=0$이다. $Bx=0$도 마찬가지이므로 $K=\ker A\cap\ker B$이다. $y\in K^\perp$, $x\in K$에 대해 $x^*Ay=(Ax)^*y=0$이고 $x^*By=0$이므로 $K^\perp$도 두 행렬 아래 불변이다.

$K^\perp$에 제한하면 $S$는 양의 정부호다. 이 공간에서 $C=S^{-1/2}AS^{-1/2}$는 양의 준정부호이고 $S^{-1/2}BS^{-1/2}=I-C\succeq0$이다. $C$의 정규직교 고유기저에서는 $I-C$도 대각화되며 대각값은 각각 $c_i,1-c_i$ ($0\le c_i\le1$)이다. 이 기저에 $S^{-1/2}$를 적용한 벡터들을 $K$의 기저와 합치면 전체 가역 기저행렬 $P$가 된다. $K$에 대응하는 대각값은 양쪽 모두 0이다. $K^\perp=\{0\}$이면 두 행렬이 모두 0이므로 임의의 가역 $P$를 쓸 수 있다. $\square$

**예제 5.10.** $A=\text{diag}(2,0,0)$, $B=\text{diag}(1,4,0)$이면 $K=\text{span}(e_3)$이다. $S|_{K^\perp}=\text{diag}(3,4)$이므로 $P=\text{diag}(1/\sqrt3,1/2,1)$를 택하면

$$P^TAP=\text{diag}(2/3,0,0),\qquad P^TBP=\text{diag}(1/3,1,0).$$

첫 두 좌표에서만 두 대각값의 합이 1이다. 세 번째 좌표는 공통 핵에 해당한다.

## 연습문제와 풀이

### 문제 1. 전치와 고유공간

$A$와 $A^T$의 특성다항식은 같지만 고유공간이 다른 예를 구하라.

**풀이.** $tI-A^T=(tI-A)^T$이어서 행렬식이 같다. $A=\begin{pmatrix}2&1\\0&3\end{pmatrix}$에 대해 $E_2(A)=\text{span}(e_1)$이다. $A^T-2I=\begin{pmatrix}0&0\\1&1\end{pmatrix}$이므로 $E_2(A^T)=\text{span}((1,-1)^T)$이다.

### 문제 2. Lagrange 다항식의 사영

$m_A(t)=\prod_{i=1}^s(t-\lambda_i)$이고 근이 서로 다르다고 하자. §5.3의 $P_i=\ell_i(A)$에 대해 $P_iP_j=\delta_{ij}P_i$임을 다항식 나눗셈으로 보이고 대각화 가능성을 설명하라.

**풀이.** $\ell_i\ell_j-\delta_{ij}\ell_i$는 모든 $\lambda_k$에서 0이므로 서로 다른 일차인수들의 곱 $m_A$로 나누어떨어진다. $A$를 대입하면 결론이 나온다. $\sum_i\ell_i=1$, $(A-\lambda_iI)P_i=0$이므로 $x=\sum_iP_ix$의 각 항은 고유공간에 있다. 5.2에 의해 이 합이 직합이고, 공간별 기저를 이어 붙이면 고유기저가 된다.

### 문제 3. 교환성과 합동

교환하지 않는 두 실대칭행렬을 골라 하나의 가역행렬로 합동 대각화하라.

**풀이.** $A=\text{diag}(1,4)$, $B=\begin{pmatrix}1&2\\2&4\end{pmatrix}$라 하자. $(AB)_{12}=2$, $(BA)_{12}=8$이다. $A^{-1/2}BA^{-1/2}=\begin{pmatrix}1&1\\1&1\end{pmatrix}$의 정규직교 고유벡터는 $(1,1)^T/\sqrt2$, $(1,-1)^T/\sqrt2$이고 고윳값은 $2,0$이다. 따라서

$$P=\frac1{\sqrt2}\begin{pmatrix}1&1\\1/2&-1/2\end{pmatrix},\qquad
P^TAP=I,\qquad P^TBP=\text{diag}(2,0).$$

### 문제 4. 중복 고윳값을 갖는 행렬

$A=\begin{pmatrix}0&-3&-3\\1&4&1\\-1&-1&2\end{pmatrix}$를 대각화하고 §5.2의 닮음 불변량을 확인하라.

**풀이.** 첫 행으로 행렬식을 전개하면

$$\chi_A(t)=t[(t-4)(t-2)+1]+3(t-3)-3(t-3)=t(t-3)^2.$$

$Ax=0$의 첫 식은 $x_2=-x_3$이고 둘째 식은 $x_1=3x_3$이다. 셋째 식도 만족하므로 $E_0=\text{span}((3,-1,1)^T)$이다. $(A-3I)x=0$의 세 식은 모두 $x_1+x_2+x_3=0$과 동치다. 따라서

$$
P=\begin{pmatrix}3&-1&-1\\-1&1&0\\1&0&1\end{pmatrix},\qquad
D=\text{diag}(0,3,3).
$$

$\det P=3$이며 각 열에 $A$를 적용하면 $AP=PD$이다. 두 행렬의 크기는 $3$, 계수는 $2$, 핵 차원은 $1$, 특성다항식은 $t(t-3)^2$, 대각합은 $6$, 행렬식은 $0$이다. $a_0=g_0=1$이고 $a_3=g_3=2$이며, 최소다항식은 $t(t-3)$이다. $k\ge1$에서 $A^k$와 $D^k$의 계수는 모두 $2$이다.

### 문제 5. Cayley–Hamilton에 의한 고차식 계산

예제 5.3의 $M$에 대해 $3M^5-5M^4$를 다항식 나눗셈으로 구하라.

**풀이.** $s=t-1$로 두면 $\chi_M(t)=s^3$이다. $(1+s)^5$와 $(1+s)^4$의 $s^2$ 이하 항을 모으면

$$3(1+5s+10s^2)-5(1+4s+6s^2)=-2-5s=3-5t.$$

따라서 차이는 $(t-1)^3$의 배수이고, Cayley–Hamilton 정리로 $3M^5-5M^4=3I-5M$이다.

### 문제 6. 복소 내적

$u=(1-i,4+2i,3)^T$, $v=(2,3i,4-i)^T$, $w=(2+i,-2i,4-5i)^T$에 대해 $\overline{\langle u,w\rangle+\langle\|u\|v,u\rangle}$를 구하라.

**풀이.**

$$
\begin{aligned}
\|u\|^2&=2+20+9=31,\\
u^*w&=(1+i)(2+i)+(4-2i)(-2i)+3(4-5i)=9-20i,\\
v^*u&=2(1-i)-3i(4+2i)+3(4+i)=20-11i.
\end{aligned}
$$

$\|u\|$는 실수이므로 답은 $(9+20\sqrt{31})+i(20+11\sqrt{31})$이다.

### 문제 7. 실수행렬의 켤레 고윳값

실수 $2\times2$ 행렬 $A$에 대해 $\text{tr}(A)^2-4\det A<0$이면 복소 고윳값이 켤레쌍임을 보이라.

**풀이.** $\chi_A(t)=t^2-\text{tr}(A)t+\det A$의 판별식이 음수다. 근의 공식에서 두 근은 공통 실수부 $\text{tr}(A)/2$와 서로 반대인 비영 허수부 $\pm\sqrt{4\det A-\text{tr}(A)^2}/2$를 가지므로 켤레다.

### 문제 8. 에르미트행렬의 스펙트럼 사영

예제 5.7의 행렬 $A$를 유니터리 대각화하고, 그 결과로 $A^{1/2}$을 구하라.

**풀이.** 예제 5.7에서 구한 $Q$로 $Q^*AQ=\text{diag}(1,4)$이다. 각 고윳값에 대한 정사영은 $P_1=(4I-A)/3$, $P_4=(A-I)/3$이다. 따라서

$$
A^{1/2}=P_1+2P_4=\frac{A+2I}{3}
=\frac13\begin{pmatrix}4&1+i\\1-i&5\end{pmatrix}.
$$

실제로 $A^2-5A+4I=0$이므로 $(A+2I)^2=9A$이고, 이 제곱근의 고윳값은 $1,2$다.

### 추가 증명 문제

1. 켤레사상이 실수선형이고 복소선형성을 만족하지 않음을 보이라.
2. 켤레전치에서 행렬곱의 순서가 뒤집힘을 성분별로 보이라.
3. 정규행렬 $A$의 고유벡터 $v$가 $A^*$의 고유벡터임을 보이고 고윳값을 구하라.
4. 에르미트행렬과 유니터리행렬이 정규임을 보이고, 두 조건을 모두 만족하지 않는 정규행렬의 예를 구하라.
5. $r(A)$와 비영 고윳값의 개수가 같은 행렬이 대각화될 수 없는 예를 구하라.

**풀이.**

1. $a,b\in\mathbb R$이면 $\overline{au+bv}=a\bar u+b\bar v$이다. $v\ne0$이고 $a=i$이면 $\overline{iv}=-i\bar v\ne i\bar v$이다.
2. $((AB)^*)_{ij}=\overline{(AB)_{ji}}=\sum_k\bar b_{ki}\bar a_{jk}=(B^*A^*)_{ij}$이다.
3. $B=A-\lambda I$가 정규이므로 $\|B^*v\|^2=\|Bv\|^2=0$이다. 따라서 $A^*v=\bar\lambda v$이다.
4. 에르미트에서는 $A^*A=AA^*=A^2$이다. 유니터리에서는 $A^*A=I$이고 정사각이므로 $A^*=A^{-1}$, 따라서 $AA^*=I$이다. $\text{diag}(2,i)$는 정규이고, 대각의 $i$ 때문에 에르미트가 아니며, $|2|\ne1$이라 유니터리가 아니다.
5. $A=J_2(1)$이면 $r(A)=2$이고 중복도를 포함한 비영 고윳값은 두 개다. 그러나 $E_1=\text{span}(e_1)$이므로 대각화되지 않는다.

## 참고문헌

- Sheldon Axler, *Linear Algebra Done Right*, 4판, 5장 (불변부분공간, 최소다항식 및 대각화), 7장 (수반과 스펙트럼 정리), 8장 (일반화 고유공간과 Jordan 표준형). [저자 공개본](https://linear.axler.net/LADR4e.pdf)
- Gilbert Strang, MIT 18.065, 강의 4 (고윳값, 닮음, 대칭행렬과 양의 정부호). [MIT OpenCourseWare](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/resources/lecture-4-eigenvalues-and-eigenvectors/)
