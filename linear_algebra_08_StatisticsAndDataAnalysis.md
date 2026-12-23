# 08. 통계학과 데이터 분석의 응용

04의 정사영과 최소제곱, 06의 행렬분해를 바탕으로 회귀·공분산·자료 압축을 다룬다. 이후 인접행렬의 순위 계산과 구조방정식의 충격 전파에 같은 연산을 적용한다. 행렬과 벡터는 실수이고 자료행렬의 행은 관측, 열은 변수다. $P_V$는 부분공간 $V$로의 유클리드 정사영이고, $P_X=P_{\text{Col}X}=XX^+$, $M_X=I-P_X$이다. $r(X)$는 행렬 계수, $X^+$는 Moore–Penrose 역행렬이다.

## 8.1. 평균, 중심화와 공분산

$\mathbf1_n=(1,\ldots,1)^T$라 하자. $A\in\mathbb R^{m\times n}$에 대해 $A\mathbf1_n$은 행합, $\mathbf1_m^TA$는 열합이다. $J_{m\times n}=\mathbf1_m\mathbf1_n^T$는 모든 원소가 $1$인 행렬이다. $n\ge1$에서 $J=J_{n\times n}$은 대칭이고 상이 $\text{span}(\mathbf1_n)$이므로 계수가 $1$이다. $\mathbf1_n^T\mathbf1_n=n$이므로 $J^2=nJ$, 귀납적으로 $J^k=n^{k-1}J$ ($k\ge1$)이다.

평균행렬과 중심화행렬을

$$P_1=J/n,\qquad M_1=I_n-P_1$$

로 둔다. $P_1^2=P_1=P_1^T$이고, $M_1^2=M_1=M_1^T$이다. $P_1M_1=M_1P_1=0$이고 따라서 $JM_1=M_1J=0$이다. $P_1$은 $\mathbf1_n$ 방향으로 사영하며 $M_1$은 그 직교여공간으로 사영한다.

$$
\bar x=\mathbf1_n^Tx/n,\quad P_1x=\bar x\mathbf1_n,\quad M_1x=x-\bar x\mathbf1_n,\quad
\ker P_1=\{x:\mathbf1_n^Tx=0\},\quad M_1\mathbf1_n=0.
$$

사영의 대각합은 계수이므로 $r(P_1)=\text{tr}P_1=1$이고 $r(M_1)=\text{tr}M_1=n-1$이다. 스칼라 평균 $\bar x$와 달리 $x^TJx/n=n\bar x^2$는 평균 방향 성분의 노름 제곱이다.

자료벡터 $w,z$의 중심화 제곱합과 교차합은 $M_1^TM_1=M_1$에 의해

$$
\begin{aligned}
S_{ww}&=\|M_1w\|^2=w^TM_1w=w^Tw-\frac{(\mathbf1^Tw)^2}{n},\\
S_{zw}&=(M_1z)^TM_1w=z^TM_1w=z^Tw-\frac{(\mathbf1^Tz)(\mathbf1^Tw)}{n}
\end{aligned}
$$

이다. $n>1$에서 표본공분산은 $S_{zw}/(n-1)$이고 두 표본분산이 양수이면 표본상관은 $S_{zw}/\sqrt{S_{zz}S_{ww}}$이다. 따라서 표본상관은 중심화된 두 벡터의 각도의 코사인이다. $w=(1,2,3)^T$이면 $P_1w=(2,2,2)^T$, $M_1w=(-1,0,1)^T$, $S_{ww}=2$이고 표본분산은 $1$이다. 첫 행이 $\mathbf1_n^T/\sqrt n$인 직교 Helmert 행렬 $H$에서는 $H\mathbf1_n=\sqrt n e_1$이므로 $HM_1H^T=\text{diag}(0,I_{n-1})$이다. 나머지 좌표는 평균 방향에 직교하는 대비다.

**정리 8.1 (표본공분산과 특이성).** $X\in\mathbb R^{n\times p}$, $n>1$, $X_c=M_1X$이면 $S=X_c^TX_c/(n-1)$이다. 따라서

$$S\succeq0,\qquad \ker S=\ker X_c,\qquad r(S)=r(X_c)\le\min(p,n-1).$$

실제로 $a^TSa=\|X_ca\|^2/(n-1)$이다. $Sa=0$이면 이 값이 $0$이어서 $X_ca=0$이고, 역은 곱셈에서 바로 나온다. $X_c$의 열들이 $\mathbf1_n^\perp$에 들어가므로 계수 상계를 얻는다. 특히 $p\ge n$이면 $S$는 특이하다. $S$가 특이할 필요충분조건은 어떤 $a\ne0$에 대해 $Xa$가 모든 관측에서 일정한 것이다. 이는 $X_ca=0$과 $Xa\in\ker M_1=\text{span}(\mathbf1_n)$의 동치에서 따른다.

확률벡터 $U$의 공분산 $\Sigma=E[(U-\mu)(U-\mu)^T]$도 준정부호다. $a^T\Sigma a=\text{Var}(a^TU)$이기 때문이다. $\Sigma a=0$이면 이 분산이 $0$이므로 $a^TU=a^T\mu$가 거의 확실하게 성립한다. 역으로 이 관계가 성립하면 $\Sigma a=E[(U-\mu)(U-\mu)^Ta]=0$이다. 따라서 모집단의 특이성은 확률벡터의 아핀 제약, 표본의 특이성은 관측된 자료의 아핀 제약에 대응한다.

## 8.2. 이차형식, 회귀 자유도와 Gauss–Markov 정리

### 8.2.1. 기댓값과 제곱합

유한 이차모멘트를 갖는 $e$의 평균과 공분산을 $\mu,\Sigma$라 하자. 고정 행렬 $C$에 대해

$$E[e^TCe]=\text{tr}(C\Sigma)+\mu^TC\mu.$$

실제로 $e^TCe=\text{tr}(Cee^T)$이고 $E[ee^T]=\Sigma+\mu\mu^T$이므로 대각합의 선형성을 적용하면 된다. $C=C(X)$가 설계에 의존하면 $X$에 조건부로 같은 계산을 한다. 이때 $E[e^TC(X)e\mid X]=\text{tr}(C(X)E[ee^T\mid X])$이다.

$y=X\beta+e$에서 $E[e\mid X]=\mu_X$, $\text{Cov}(e\mid X)=\Sigma_X$라 하자. 고정 설계에서는 조건부 표기를 생략할 수 있다. $M_XX=0$이고 $M_X^TM_X=M_X$이므로

$$
\mathrm{RSS}=\|M_Xy\|^2=e^TM_Xe,\qquad
E[\mathrm{RSS}\mid X]=\text{tr}(M_X\Sigma_X)+\|M_X\mu_X\|^2.
$$

$\mu_X=0$, $\Sigma_X=\sigma^2I_n$이면 $E[\mathrm{RSS}\mid X]=\sigma^2(n-r(X))$이다. 따라서 $n>r(X)$에서 $\mathrm{RSS}/(n-r(X))$는 조건부 불편추정량이다. 여기서 필요한 표준 공분산 가정은 모든 분산이 $\sigma^2$이고 서로 다른 오차의 공분산이 $0$이라는 것이다. 예를 들어 절편만 있는 $n=2$ 설계에서 $\Sigma_X=\sigma^2\begin{pmatrix}1&\rho\\\rho&1\end{pmatrix}$이면 $M_X=\tfrac12\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$이고 $E[\mathrm{RSS}\mid X]=\sigma^2(1-\rho)$이다.

절편이 포함되어 $\mathbf1_n\in\text{Col}X$이면 04 정리 4.12에 의해

$$I-P_1=(P_X-P_1)+M_X.$$

두 항은 각각 $\text{Col}X\cap\mathbf1_n^\perp$와 $(\text{Col}X)^\perp$로의 정사영이다. 두 상이 직교하므로

$$
\underbrace{y^TM_1y}_{\mathrm{TSS}}
=\underbrace{y^T(P_X-P_1)y}_{\mathrm{ESS}}
+\underbrace{y^TM_Xy}_{\mathrm{RSS}}.
$$

첫 사영의 계수는 $r(X)-1$, 둘째의 계수는 $n-r(X)$이다. $\hat y=P_Xy$라 두면 $\mathbf1^T(y-\hat y)=0$이어서 $\bar{\hat y}=\bar y$이며, $\mathrm{ESS}=\|\hat y-\bar y\mathbf1_n\|^2$이다. 절편 없이도 $y^Ty=\|\hat y\|^2+\mathrm{RSS}$는 성립한다. 중심화된 분해에는 절편 방향의 포함이 쓰였다. $\mathrm{TSS}>0$일 때 $R^2=\mathrm{ESS}/\mathrm{TSS}$이며, $\text{tr}P_X/n=r(X)/n$은 설계공간의 차원 비율이다.

### 8.2.2. 정규오차와 Cochran 정리

**정리 8.2.** $z\sim N(0,I_n)$이고 $Q_1,\ldots,Q_k$가 쌍마다 상이 직교하는 정사영이면 $z^TQ_i z$는 서로 독립이고 각각 $\chi^2_{r(Q_i)}$를 따른다. 계수 $0$이면 해당 확률변수는 상수 $0$이다.

**증명.** 각 상의 정규직교기저를 합쳐 전체 기저로 확장한다. 이 직교좌표에서 $Q_i$는 자기 상에 해당하는 좌표만 남긴다. 표준정규벡터는 직교변환 뒤에도 독립인 $N(0,1)$ 좌표를 가지므로, 각 이차형식은 서로 겹치지 않는 좌표 블록의 제곱합이다. 따라서 분포와 독립성이 동시에 따른다. $\square$

고전적인 분해형에서 $Q_i$가 대칭이고 $\sum_iQ_i=I$, $\sum_i r(Q_i)=n$이면 이 정리를 적용할 수 있다. 모든 벡터가 $\sum_iQ_i x$로 표현되므로 상들의 합이 전체 공간이며, 계수 합 조건으로 그 합은 직합이다. $v\in\text{im}Q_j$를 $v=\sum_iQ_i v$로 분해하면 유일성에 의해 $Q_jv=v$이고 다른 성분은 $0$이다. 따라서 각 $Q_j$는 멱등이고 대칭이므로 정사영이다. 다른 상이 그 핵에 포함되므로 상들은 서로 직교한다.

$e\mid X\sim N(0,\sigma^2I_n)$이면 $\mathrm{RSS}/\sigma^2\mid X\sim\chi^2_{n-r(X)}$이다. 중첩 모형 $W_R\subseteq W_F$의 정사영이 각각 $P_R,P_F$이고 $d=r(P_F)-r(P_R)>0$, $\nu=n-r(P_F)>0$라고 하자. 귀무가설에서 참평균이 $W_R$에 속하면 $(P_F-P_R)y=(P_F-P_R)e$이다. $P_F-P_R$와 $I-P_F$의 상이 직교하므로

$$
\frac{y^T(P_F-P_R)y/d}{y^T(I-P_F)y/\nu}\ \bigg|\ X\ \sim F_{d,\nu}.
$$

분포 유도에는 정규성과 귀무평균 조건이 쓰이며, 앞 절의 RSS 기댓값은 이차모멘트로 결정된다.

### 8.2.3. Gauss–Markov 정리

$X$가 최대 열계수이고 $E[e\mid X]=0$, $\text{Cov}(e\mid X)=\sigma^2 I$라 하자. $L_0=(X^TX)^{-1}X^T$이면 $\hat\beta=L_0y$이고 $L_0X=I$이므로 불편이다. 모든 $\beta$에서 불편인 다른 선형 추정량 $Ly$는 $LX=I$를 만족한다. $D=L-L_0$라 하면 $DX=0$이고

$$L_0D^T=(X^TX)^{-1}(DX)^T=0.$$

따라서

$$
\text{Cov}(Ly\mid X)-\text{Cov}(\hat\beta\mid X)
=\sigma^2DD^T\succeq0.
$$

즉 모든 선형대비 $a^T\beta$에서 $a^T\hat\beta$의 분산이 다른 선형 불편추정량의 분산 이하이다. 이 명제에 필요한 분포 정보는 평균과 공분산이다.

## 8.3. FWL 정리와 부분상관

$y\in\mathbb R^n$, 통제 블록 $Z$, 관심 블록 $X$에 대해 $M_Z=I-P_Z$, $\widetilde X=M_ZX$, $\widetilde y=M_Zy$라 하자. 04 정리 4.14에 의해

$$
\text{Col}[Z\ X]=\text{Col}Z\oplus_\perp\text{Col}\widetilde X,\qquad
P_{[Z\ X]}=P_Z+P_{\widetilde X}.
$$

$\text{Col}\widetilde X$는 전체 설계의 열공간 안에서 $\text{Col}Z$에 직교하는 공간이다.

**정리 8.3 (Frisch–Waugh–Lovell).** 전체 회귀의 $\beta$ 해집합은 잔차화 회귀 $\min_\beta\|\widetilde y-\widetilde X\beta\|^2$의 해집합과 같다. 전체 설계 $[Z\ X]$가 최대 열계수이면 해는 유일하며

$$\hat\beta=(X^TM_ZX)^{-1}X^TM_Zy.$$

**정사영을 이용한 증명.** $\beta$를 고정하고 $u=y-X\beta$라 두면

$$\|u-Z\gamma\|^2=\|M_Zu\|^2+\|P_Zu-Z\gamma\|^2.$$

두 항이 직교하고, $P_Zu\in\text{Col}Z$이므로 둘째 항을 $0$으로 만드는 $\gamma$가 존재한다. 따라서 $\gamma$에 관한 최솟값은 첫 항이다. 어떤 $\beta$가 이 최솟값을 최소화하면 그에 대응하는 $\gamma$를 택해 전체 최소점을 얻는다. 역으로 전체 최소점은 고정한 $\beta$에서 둘째 항을 $0$으로 만들어야 하고 첫 항도 가능한 최솟값이어야 한다. 최대 열계수일 때 $\widetilde Xb=0$이면 $Xb\in\text{Col}Z$여서 어떤 $a$에 대해 $Xb=Za$이다. $[Z\ X](-a,b)^T=0$으로부터 $b=0$이므로 $\widetilde X$는 최대 열계수다. $M_Z^TM_Z=M_Z$를 정규방정식에 대입하면 공식이 나온다. $\square$

**블록 정규방정식으로 확인.** 최대 열계수에서

$$
\begin{pmatrix}Z^TZ&Z^TX\\X^TZ&X^TX\end{pmatrix}
\binom{\hat\gamma}{\hat\beta}
=\binom{Z^Ty}{X^Ty}.
$$

첫 행에서 $\hat\gamma=(Z^TZ)^{-1}Z^T(y-X\hat\beta)$이다. 두 번째 행에 대입하면

$$
\big[X^TX-X^TZ(Z^TZ)^{-1}Z^TX\big]\hat\beta
=X^Ty-X^TZ(Z^TZ)^{-1}Z^Ty.
$$

좌변 행렬은 $Z^TZ$에 대한 Schur 보완 $X^TM_ZX$이고 우변은 $X^TM_Zy$다.

$\widetilde X^Ty=\widetilde X^T\widetilde y$이므로 $y$를 그대로 두고 $\widetilde X$에 회귀해도 $\beta$ 해집합은 같다. 이때 적합값은 $P_{\widetilde X}y$이며, 전체 모형의 적합값은 여기에 $P_Zy$를 더한 값이다. $X$를 그대로 두고 $y$만 잔차화하면 계수행렬이 일반적으로 $X^TX$가 된다.

**순차 제곱합.** $y^TP_{[Z\ X]}y=y^TP_Zy+y^TP_{\widetilde X}y$이고, 두 모형의 RSS 차이는 $y^TP_{\widetilde X}y$이다. 절편을 처음에 넣으면 평균 성분을 제외한 순차 설명제곱합을 얻는다. 예를 들어 중심화된 관측공간에서 정규직교벡터 $u,v$를 택하고 $y=u$라 하자. $u$를 먼저 넣으면 추가 설명량은 $1$이고 $u+v$의 추가 설명량은 $0$이다. 반대 순서에서는 $u+v$가 먼저 $1/2$를 설명하고 $u$가 남은 $1/2$를 설명한다. 전체 설명량은 두 순서에서 같다. 이 연산은 회귀의 순차 잔차화이며 §8.6의 주성분 제거는 공분산의 고유방향을 사용한다.

**부분상관.** $Z$에 절편이 포함되어 있으면 $M_Zx,M_Zy$의 평균은 $0$이다. 두 잔차가 비영일 때 그 상관은

$$r_{xy\cdot Z}=\frac{x^TM_Zy}{\sqrt{x^TM_Zx}\sqrt{y^TM_Zy}}.$$

단일 관심 변수 $x$의 계수는

$$\hat\beta=\frac{x^TM_Zy}{x^TM_Zx}
=r_{xy\cdot Z}\sqrt{\frac{y^TM_Zy}{x^TM_Zx}}.$$

분모의 제곱합에 같은 자유도 규약을 쓰면 제곱근은 잔차 표준편차의 비다. $y$의 잔차만 영이면 부분상관은 정의되지 않아도, $M_Zx\ne0$인 한 회귀계수는 $0$이다. 관심 블록이 여러 열이면 각 계수는 나머지 열을 통제한 단일 계수로 해석할 수 있다. 블록 전체의 부분 $R^2$는 축소 RSS가 양수일 때 $(\mathrm{RSS}_R-\mathrm{RSS}_F)/\mathrm{RSS}_R=\|P_{\widetilde X}y\|^2/\|M_Zy\|^2$이다. 인과효과를 해석하려면 통제변수 선택과 교란에 관한 식별 가정이 필요하다.

**계산 예제.** $\mathbb R^4$에서 $u=(1,-1,0,0)^T$, $v=(0,0,1,-1)^T$, $r=(1,1,-1,-1)^T$를 두자. 세 벡터는 평균이 $0$이고 쌍마다 직교한다. $Z=[\mathbf1_4\ u]$, $x=u+v$, $y=3u+2v+r$이면 $M_Zx=v$이고 $M_Zy=2v+r$이다. 따라서 $x$의 계수는 $v^T(2v+r)/(v^Tv)=2$다. 전체 회귀의 적합값은 $3u+2v=u+2x$이므로 $u$의 계수는 $1$, 절편은 $0$이다. 축소 모형의 RSS는 $\|2v+r\|^2=12$, 전체 RSS는 $\|r\|^2=4$다. 추가 설명제곱합은 $8$이고 부분 $R^2$는 $8/12=2/3$이다. 부분상관은 $v^T(2v+r)/(\sqrt2\sqrt{12})=\sqrt{2/3}$이다.

## 8.4. GLS, Schur 보완과 정밀도행렬

### 8.4.1. 가중 최소제곱과 가중 정사영

오차의 참 조건부 공분산이 $\Sigma\succ0$이고 $E[e\mid X]=0$이라고 하자. $\Omega=\Sigma^{-1}$로 두면 GLS는

$$
\min_\beta (y-X\beta)^T\Omega(y-X\beta)
=\min_\beta\|\Sigma^{-1/2}y-\Sigma^{-1/2}X\beta\|^2
$$

를 푼다. $\Sigma^{-1/2}$는 가역이므로 $X$의 열 독립성을 보존한다. 최대 열계수에서 변환된 정규방정식을 풀면

$$
\hat\beta_{\rm GLS}=(X^T\Omega X)^{-1}X^T\Omega y,\qquad
P_\Omega=X(X^T\Omega X)^{-1}X^T\Omega.
$$

$K=X^T\Omega X$라 하면 $P_\Omega^2=XK^{-1}KK^{-1}X^T\Omega=P_\Omega$이다. 상은 $\text{Col}X$에 포함되고 $P_\Omega Xa=Xa$이므로 정확히 그 열공간이다. $P_\Omega^T\Omega=\Omega P_\Omega$이므로 가중내적 $\langle u,v\rangle_\Omega=u^T\Omega v$에서는 자기수반이다. 잔차는 $X^T\Omega(y-P_\Omega y)=0$을 만족한다. 보통 내적을 사용하는 변환 좌표에서는 $\Sigma^{-1/2}P_\Omega\Sigma^{1/2}$가 대칭인 정사영이다.

$\hat\beta_{\rm GLS}-\beta=K^{-1}X^T\Omega e$이므로 그 조건부 공분산은 $K^{-1}X^T\Omega\Sigma\Omega XK^{-1}=K^{-1}$이다. 변환된 오차는 공분산이 $I$이므로 §8.2.3의 Gauss–Markov 증명을 그대로 적용할 수 있다.

### 8.4.2. 최적 선형 예측과 조건부 공분산

중심화한 확률벡터 $U,V$의 공분산 블록을 $\Sigma_{UU},\Sigma_{UV},\Sigma_{VU},\Sigma_{VV}$라 하자. $\Sigma_{UU}$가 가역일 때 $C=\Sigma_{VU}\Sigma_{UU}^{-1}$, $R=V-CU$로 둔다. 그러면

$$
\text{Cov}(R,U)=\Sigma_{VU}-C\Sigma_{UU}=0.
$$

임의의 행렬 $D$에 대해 $V-DU=R+(C-D)U$이다. 교차 공분산이 사라지므로

$$
\text{Cov}(V-DU)
=\text{Cov}(R)+(C-D)\Sigma_{UU}(C-D)^T\succeq\text{Cov}(R).
$$

따라서 $CU$가 선형 예측이며, 제곱오차 기댓값을 최소화한다. 평균을 제거하지 않은 경우에는 $\mu_V+C(U-\mu_U)$가 아핀 예측이다. 잔차 공분산을 전개하면

$$
\begin{aligned}
\text{Cov}(R)
&=\Sigma_{VV}-C\Sigma_{UV}-\Sigma_{VU}C^T+C\Sigma_{UU}C^T\\
&=\Sigma_{VV}-\Sigma_{VU}\Sigma_{UU}^{-1}\Sigma_{UV}
=:S_{V\cdot U}.
\end{aligned}
$$

마지막 행렬이 $\Sigma_{UU}$에 대한 Schur 보완이다. 공동정규라면 $(U,R)$도 공동정규이고 교차 공분산이 $0$이므로 독립이다. 따라서 $\text{Cov}(V\mid U)=S_{V\cdot U}$이고 $E[V\mid U]=CU$이다. 일반 분포의 예로 $U\sim N(0,1)$, $V=U^2-1$이면 $\text{Cov}(U,V)=0$이고 선형 잔차의 분산은 $2$다. 한편 $U$를 알면 $V$가 정해지므로 $\text{Var}(V\mid U)=0$이다.

### 8.4.3. 정밀도행렬과 부분상관

전체 공분산 $\Sigma\succ0$의 역행렬 $K=\Sigma^{-1}$을 **정밀도행렬**이라 한다. 관심 변수 두 개를 $V=(V_i,V_j)^T$, 나머지를 $U$로 놓자. 아무 변수도 통제하지 않으면 아래 $S_{V\cdot U}$는 $\Sigma_{VV}$로 해석한다. 블록 소거로

$$
\Sigma=
\begin{pmatrix}I&0\\C&I\end{pmatrix}
\begin{pmatrix}\Sigma_{UU}&0\\0&S_{V\cdot U}\end{pmatrix}
\begin{pmatrix}I&C^T\\0&I\end{pmatrix}
$$

를 얻는다. 실제로 $C\Sigma_{UU}=\Sigma_{VU}$이고 아래 오른쪽 블록의 곱은 $C\Sigma_{UU}C^T+S_{V\cdot U}=\Sigma_{VV}$이다. 인수들을 역순으로 뒤집으면 $K$의 $VV$ 블록은 $S_{V\cdot U}^{-1}$이다. $S_{V\cdot U}=\begin{pmatrix}a&c\\c&b\end{pmatrix}$라 하면

$$K_{VV}=\frac{1}{ab-c^2}\begin{pmatrix}b&-c\\-c&a\end{pmatrix},\qquad
\rho_{ij\cdot U}=\frac{c}{\sqrt{ab}}=-\frac{K_{ij}}{\sqrt{K_{ii}K_{jj}}}.$$

따라서 공동정규분포에서 $K_{ij}=0$이면 두 변수의 조건부 공분산이 $0$이고 조건부 독립이다. 역도 성립한다. 일반 분포에서는 이 공식이 선형 잔차의 상관을 표현한다.

## 8.5. 다변량 Gaussian 적분과 백색화

**정리 8.4 (Aitken 적분).** 실대칭 $A\succ0$, $b\in\mathbb R^n$이면

$$
\int_{\mathbb R^n}e^{-x^TAx/2+b^Tx}\,dx
=(2\pi)^{n/2}(\det A)^{-1/2}\exp\!\left(\tfrac12b^TA^{-1}b\right).
$$

**증명.** $m=A^{-1}b$이면 지수는 $-(x-m)^TA(x-m)/2+b^TA^{-1}b/2$이다. $z=A^{1/2}(x-m)$로 바꾸면 $x=m+A^{-1/2}z$이고 체적 배율은 $|\det A^{-1/2}|=(\det A)^{-1/2}$이다. 남은 적분은 각 좌표의 $\int_{\mathbb R}e^{-s^2/2}ds=\sqrt{2\pi}$의 곱이다. $\square$

$\Sigma\succ0$이고 $U$의 평균이 $\mu$이면 $Z=\Sigma^{-1/2}(U-\mu)$는 평균 $0$, 공분산 $I$이다. $\Sigma=LL^T$인 Cholesky 인수도 $L^{-1}\Sigma L^{-T}=I$이므로 같은 백색화를 제공한다. $U$가 공동정규이면 $Z\sim N(0,I)$이다. 반대로 $Z\sim N(0,I)$에서 $U=\mu+LZ$를 만들면 지정한 평균과 공분산의 정규벡터가 된다. 특이 공분산에서는 가역변환이 계수를 보존하므로 전체 공간에서 공분산 $I$를 만들 수 없다. 양의 고윳값 블록 $Q_r\Lambda_rQ_r^T$에서 $\Lambda_r^{-1/2}Q_r^T(U-\mu)$는 $r$차원 공분산 $I_r$를 갖는다.

## 8.6. PCA, 저계수 압축과 Ridge

PCA에서는 자료의 변동을 가장 많이 보존하는 방향을 찾아 저차원으로 표현한다. Ridge 회귀에서는 작은 특잇값을 갖는 방향에서 회귀계수가 지나치게 커지는 현상을 억제한다. 두 방법에서 특잇값이 어떤 역할을 하는지는 자료행렬과 회귀계수를 특이벡터 방향으로 나누어 보면 드러난다.

### 8.6.1. 설명분산과 복원오차
TODO:
#### 중심화한 자료와 표본공분산

$n>1$이고, 자료행렬 $X\in\mathbb R^{n\times p}$의 $i$번째 행이 관측벡터 $x_i^T$라고 하자. 평균벡터 $\bar x$와 중심화행렬 $M_1$을

$$
\bar x=\frac1n X^T\mathbf1_n,\qquad
M_1=I_n-\frac1n\mathbf1_n\mathbf1_n^T
$$

로 두면 중심화 자료행렬은

$$
X_c=M_1X=X-\mathbf1_n\bar x^T
$$

이다. 따라서 $X_c$의 $i$번째 행은 $(x_i-\bar x)^T$이고, 각 열의 평균은 $0$이다. 표본공분산행렬은

$$
S=\frac{1}{n-1}X_c^TX_c
=\frac{1}{n-1}\sum_{i=1}^n(x_i-\bar x)(x_i-\bar x)^T
$$

이다.

$X_c$의 완전 SVD를 $X_c=U\Sigma V^T$라 하자. $U^TU=I_n$이므로

$$
\begin{aligned}
S
&=\frac{1}{n-1}(U\Sigma V^T)^T(U\Sigma V^T)\\
&=\frac{1}{n-1}V\Sigma^TU^TU\Sigma V^T\\
&=V\left(\frac{\Sigma^T\Sigma}{n-1}\right)V^T.
\end{aligned}
$$

$V=[v_1\ \cdots\ v_p]$의 열은 $S$의 정규직교 고유기저다. 특잇값을 내림차순으로 놓고, 필요한 경우 뒤에 $0$을 붙여 $\sigma_1,\ldots,\sigma_p$로 쓰면

$$
Sv_j=\lambda_jv_j,
\qquad
\lambda_j=\frac{\sigma_j^2}{n-1},
\qquad
\lambda_1\ge\cdots\ge\lambda_p\ge0.
$$

#### 한 방향에 대한 점수와 분산

단위벡터 $v\in\mathbb R^p$를 하나 고르자. $i$번째 중심화 관측값의 $v$ 방향 좌표는 $(x_i-\bar x)^Tv$이다. 이 좌표를 모든 관측에 대해 모은 벡터가 **점수벡터** $z=X_cv$이다. $X_c$의 각 열이 중심화되어 있으므로 $z$의 평균도 $0$이다. 따라서 점수의 표본분산은

$$
\frac{1}{n-1}z^Tz
=\frac{1}{n-1}(X_cv)^T(X_cv)
=v^TSv
$$

이다. 특히 $v=v_j$이면 그 분산은 $\lambda_j=\sigma_j^2/(n-1)$이다.

이제 $v=\sum_{j=1}^p c_jv_j$로 쓰자. $v$가 단위벡터이고 고유기저가 정규직교하므로 $\sum_jc_j^2=1$이다. 따라서

$$
v^TSv
=\sum_{i=1}^p\sum_{j=1}^p c_ic_j\lambda_j v_i^Tv_j
=\sum_{j=1}^p\lambda_jc_j^2
\le\lambda_1\sum_{j=1}^pc_j^2
=\lambda_1.
$$

이 상계는 $v=v_1$에서 달성된다. 따라서 첫 번째 주성분 방향은 최대 고윳값에 대응하는 단위 고유벡터로 택할 수 있다. 이미 $v_1,\ldots,v_{j-1}$을 골랐다면 다음 방향은 이들과 직교해야 하므로 $c_1=\cdots=c_{j-1}=0$이다. 남은 좌표의 가중평균은 $\lambda_j$ 이하이며, $v=v_j$에서 그 값을 달성한다.

고윳값이 중복되면 해당 고유공간 안에서 여러 정규직교 방향을 고를 수 있다. 특히 절단 경계에서 $\lambda_k=\lambda_{k+1}$이면 **보존하는 $k$차원 부분공간 자체도** 여러 가지일 수 있다.

#### 여러 방향의 설명분산과 최대화

$1\le k\le p$라 하고, 정규직교 방향 $q_1,\ldots,q_k$를 모아 $Q=[q_1\ \cdots\ q_k]$로 두자. $Q^TQ=I_k$이고 점수행렬은 $Z=X_cQ\in\mathbb R^{n\times k}$이다. 이 점수들의 표본공분산행렬은

$$
\frac{Z^TZ}{n-1}
=\frac{Q^TX_c^TX_cQ}{n-1}
=Q^TSQ.
$$

대각성분이 각 점수의 분산이므로 설명분산의 합은 $\text{tr}(Q^TSQ)$이다. 이 값이 상위 $k$개 축에서 최대가 되는 이유를 직접 확인하자. $S=\sum_{i=1}^p\lambda_i v_iv_i^T$를 대입하면

$$
\text{tr}(Q^TSQ)
=\sum_{i=1}^p\lambda_i\text{tr}\bigl((Q^Tv_i)(Q^Tv_i)^T\bigr)
=\sum_{i=1}^p\lambda_i w_i,
\qquad
w_i=\|Q^Tv_i\|^2.
$$

$w_i$는 단위벡터 $v_i$를 $\text{Col}(Q)$에 정사영한 벡터의 길이 제곱이다. 실제로 $\|QQ^Tv_i\|^2=\|Q^Tv_i\|^2$이므로 $0\le w_i\le1$이다. 또한

$$
\sum_{i=1}^p w_i
=\text{tr}\left(Q^T\left(\sum_{i=1}^p v_iv_i^T\right)Q\right)
=\text{tr}(Q^TQ)=k.
$$

따라서 상위 $k$개에서 사용하지 않은 가중치의 합 $\sum_{i\le k}(1-w_i)$는 나머지 축에 배정한 가중치의 합 $\sum_{i>k}w_i$와 같다. 나머지 축의 고윳값은 모두 $\lambda_k$ 이하이고 상위 축의 고윳값은 모두 $\lambda_k$ 이상이므로

$$
\sum_{i>k}\lambda_iw_i
\le\lambda_k\sum_{i>k}w_i
=\lambda_k\sum_{i\le k}(1-w_i)
\le\sum_{i\le k}\lambda_i(1-w_i).
$$

따라서 $\text{tr}(Q^TSQ)\le\sum_{i=1}^k\lambda_i$이다. $Q=V_k=[v_1\ \cdots\ v_k]$로 두면 $i\le k$에서 $w_i=1$, $i>k$에서 $w_i=0$이므로 등호가 성립한다.

#### 정사영으로 복원하기

하나의 중심화 관측벡터 $r_i=x_i-\bar x$를 보자. 저차원 좌표는 $Q^Tr_i$이고, 이 좌표로 원래 $p$차원 공간에서 복원한 벡터는 $QQ^Tr_i$이다. 따라서 전체 자료를 행렬로 모으면 **점수는 $X_cQ$**, **중심화 자료의 복원은 $X_cQQ^T$** 이다.

각 관측에서 사영벡터 $QQ^Tr_i$와 잔차 $r_i-QQ^Tr_i$는 서로 직교한다. 피타고라스 정리를 적용하고 모든 관측에 대해 합하면

$$
\begin{aligned}
\|X_c-X_cQQ^T\|_{\mathrm F}^2
&=\|X_c\|_{\mathrm F}^2-\sum_{i=1}^n\|QQ^Tr_i\|^2\\
&=\|X_c\|_{\mathrm F}^2-\|X_cQ\|_{\mathrm F}^2\\
&=\|X_c\|_{\mathrm F}^2-(n-1)\text{tr}(Q^TSQ).
\end{aligned}
$$

첫 항 $\|X_c\|_{\mathrm F}^2$은 $Q$와 무관하다. 따라서 **정사영으로 보존하는 설명분산을 최대화하는 것과 제곱 복원오차를 최소화하는 것은 같은 문제**다.

$Q=V_k$이면 중심화 자료의 복원은 절단 SVD와 일치한다.

$$
X_cV_kV_k^T=\sum_{i=1}^{\min(k,r)}\sigma_i u_iv_i^T,
\qquad r=\text{rank}(X_c).
$$

06장의 Eckart–Young–Mirsky 정리에 따르면 이 행렬은 정사영으로 얻는 근사뿐 아니라 **계수 $k$ 이하인 모든 행렬** 중에서 Frobenius 복원오차를 최소화한다. $k\le\min(n,p)$이면 점수행렬은 $X_cV_k=U_k\Sigma_k$로도 쓸 수 있다. $k>r$일 때 추가로 보존한 방향의 점수는 모두 $0$이다.

원래 자료의 단위와 위치로 복원하려면 평균행을 다시 더한다.

$$
\widehat X=X_cV_kV_k^T+\mathbf1_n\bar x^T.
$$

총분산 $\text{tr}S$가 양수이면 누적 설명분산 비율과 제곱 복원오차는 각각 다음과 같다.

$$
\frac{\sum_{i=1}^k\lambda_i}{\sum_{i=1}^p\lambda_i}
=
\frac{\sum_{i=1}^k\sigma_i^2}{\sum_{i=1}^p\sigma_i^2},
\qquad
\|X-\widehat X\|_{\mathrm F}^2
=\sum_{i>k}\sigma_i^2.
$$

총분산이 $0$이면 모든 관측은 평균벡터와 같고, 평균행만으로 정확히 복원된다. 이 경우 설명분산 비율은 분모가 $0$이므로 정의되지 않는다.

### 8.6.2. 저장량과 작은 특잇값
TODO:
#### 절단 SVD의 저장량

일반 $m\times n$ 행렬을 원소 단위로 저장하면 $mn$개가 필요하다. 절단 SVD $U_k\Sigma_kV_k^T$를 저장할 때는 $U_k$의 $mk$개, $V_k$의 $nk$개, $\Sigma_k$의 대각성분 $k$개만 필요하다. 따라서 같은 자료형을 쓴다는 조건에서 저장하는 스칼라의 수는

$$
mk+k+nk=k(m+n+1)
$$

이다. 예를 들어 $1000\times800$ 행렬을 $k=20$으로 절단하면

$$
20(1000+800+1)=36\,020
$$

개를 저장한다. 원래 $800\,000$개의 약 $4.50\%$이며, 원소 수 기준 압축비는 약 $22.2:1$이다. 중심화 자료라면 복원을 위해 평균벡터도 저장해야 한다. 실제 파일 크기에는 자료형과 부가정보가 반영된다. 양의 특잇값 $r$개를 모두 담은 compact SVD는 정확히 복원하고, $k<r$이면 버린 특잇값의 제곱합만큼 제곱 복원오차가 생긴다.

#### Ridge 추정량을 특이벡터 방향별로 계산하기

$X\in\mathbb R^{n\times p}$와 $y\in\mathbb R^n$에 대해 다음 목적함수를 최소화하자.

$$
f_\alpha(\beta)=\|y-X\beta\|^2+\alpha\|\beta\|^2,
\qquad \alpha>0.
$$

이 식은 절편이 없는 모형에 적용할 수 있고, 절편을 따로 추정할 때는 중심화한 $X,y$에 적용한다. 목적함수를 전개하면

$$
f_\alpha(\beta)
=y^Ty-2\beta^TX^Ty+\beta^T(X^TX+\alpha I_p)\beta.
$$

따라서 그래디언트와 Hessian은

$$
\nabla f_\alpha(\beta)=2(X^TX+\alpha I_p)\beta-2X^Ty,
\qquad
H_{f_\alpha}=2(X^TX+\alpha I_p)
$$

이다. 임의의 $h\ne0$에서 $h^T(X^TX+\alpha I_p)h=\|Xh\|^2+\alpha\|h\|^2>0$이므로 Hessian은 양의 정부호다. 따라서 정규방정식의 해가 유일한 전역 최소점이다.

$$
(X^TX+\alpha I_p)\widehat\beta_\alpha=X^Ty.
$$

이제 $X=U_r\Sigma_rV_r^T$를 compact SVD라 하고, 양의 특잇값과 대응하는 특이벡터를 $\sigma_i,u_i,v_i$라 하자. $Xv_i=\sigma_i u_i$, $X^Tu_i=\sigma_i v_i$이므로

$$
X^TXv_i=\sigma_i^2v_i,
\qquad
X^Ty=\sum_{i=1}^r\sigma_i(u_i^Ty)v_i.
$$

$\widehat\beta_\alpha=\sum_{i=1}^r c_iv_i+w$, $w\in\ker X$로 분해하여 정규방정식에 대입하면

$$
\sum_{i=1}^r(\sigma_i^2+\alpha)c_iv_i+\alpha w
=\sum_{i=1}^r\sigma_i(u_i^Ty)v_i.
$$

우변은 $\ker X$에 직교하므로 핵 방향의 식은 $\alpha w=0$이다. 따라서 $w=0$이다. 나머지 방향에서는 $(\sigma_i^2+\alpha)c_i=\sigma_i(u_i^Ty)$이므로

$$
\boxed{
\widehat\beta_\alpha
=\sum_{i=1}^r\frac{\sigma_i}{\sigma_i^2+\alpha}(u_i^Ty)v_i.
}
$$

#### 작은 특잇값에 대한 절단과 Ridge의 효과

$u_i^Ty$는 관측벡터 $y$의 $u_i$ 방향 좌표다. 이 좌표가 회귀계수의 $v_i$ 방향 좌표로 바뀔 때 곱해지는 값은 다음과 같다.

| 방법 | 양의 특잇값 $\sigma_i$에 곱해지는 계수 |
|---|---|
| Moore–Penrose 의사역행렬 | $1/\sigma_i$ |
| 절단 의사역행렬 | 유지한 방향에서 $1/\sigma_i$, 버린 방향에서 $0$ |
| Ridge | $\sigma_i/(\sigma_i^2+\alpha)$ |

의사역행렬에서는 $\sigma_i$가 작을수록 $u_i$ 방향의 관측 오차가 크게 증폭된다. Ridge의 계수를

$$
\frac{\sigma_i}{\sigma_i^2+\alpha}
=
\frac{\sigma_i^2}{\sigma_i^2+\alpha}\cdot\frac1{\sigma_i}
$$

로 쓰면, 의사역행렬 해에 방향별 축소율 $\sigma_i^2/(\sigma_i^2+\alpha)$을 적용한다는 점이 보인다. $\sigma_i^2$가 $\alpha$보다 훨씬 작으면 축소율은 $0$에 가깝고, 훨씬 크면 $1$에 가깝다. 이 계산이 다음 티호노프 정칙화 절에서 다루는 **원본 신호 복원에서 잡음 증폭을 줄이는 원리**와 같다.

**예제.** $X=\text{diag}(1,1/100)$, $y=(0,1)^T$, $\alpha=1/100$이라 하자. 역행렬을 적용한 해는 $X^{-1}y=(0,100)^T$이다. Ridge에서는

$$
X^TX+\alpha I_2
=\begin{pmatrix}101/100&0\\0&101/10000\end{pmatrix},
\qquad
X^Ty=\begin{pmatrix}0\\1/100\end{pmatrix}.
$$

따라서 첫째 좌표는 $0$이고, 둘째 좌표는 $(1/100)/(101/10000)=100/101$이다. 관측값의 둘째 좌표가 $\delta$만큼 변하면 역행렬 해의 둘째 좌표는 $100\delta$만큼, Ridge 해에서는 $(100/101)\delta$만큼 변한다.

마지막으로 $X,y$를 고정하고 $\alpha\downarrow0$으로 보내면, 각 양의 특잇값에 대해 $\sigma_i/(\sigma_i^2+\alpha)\to1/\sigma_i$이다. 합은 유한하고 핵 방향의 성분은 모든 $\alpha>0$에서 $0$이므로 $\widehat\beta_\alpha\to X^+y$이다. 따라서 이 극한은 **최소제곱해 중 유클리드 노름이 가장 작은 해**다.

### 티호노프 정칙화 (Tikhonov regularization)
TODO:
#### 원본 신호 복원과 작은 특잇값의 문제

초점이 맞지 않은 사진에서 원래 장면을 복원한다고 하자. 원본 영상의 픽셀값을 벡터 $x$, 센서가 기록한 픽셀값을 벡터 $y$로 나타내면, 관측 과정을 다음과 같이 모델링할 수 있다.

$$
y=Ax+\varepsilon.
$$

여기서 $A$는 원본 신호가 센서에 전달되는 과정을 나타내는 행렬이고, $\varepsilon$은 센서 잡음이나 측정 오차다. 원본과 관측의 좌표가 같고, 신호가 변형 없이 전달되며 잡음이 없는 이상적인 경우에는 $A=I_n$, $\varepsilon=0$이므로 $y=x$이다. 초점이 맞지 않으면 원본의 한 지점에서 나온 빛이 센서의 여러 픽셀에 퍼진다. 이 경우 $A$는 주변 픽셀의 값을 섞는 **흐림 연산**을 나타낸다.

$A$가 가역이고 잡음이 없다면 $A^{-1}y=x$로 원본을 정확히 복원할 수 있다. 그러나 잡음이 있는 관측값에 같은 계산을 적용하면

$$
A^{-1}y=A^{-1}(Ax+\varepsilon)=x+A^{-1}\varepsilon
$$

이므로 복원 오차는 $A^{-1}\varepsilon$이다. 이 오차가 커지는 이유는 특잇값 분해에서 확인할 수 있다. $Av_i=\sigma_i u_i$이면 $A^{-1}u_i=v_i/\sigma_i$이다. 따라서 센서 잡음에 $u_i$ 방향의 성분 $\eta u_i$가 섞여 있으면, 복원 결과에는 $(\eta/\sigma_i)v_i$가 더해진다. **$\sigma_i$가 매우 작으면 작은 측정 오차도 역변환에서 크게 증폭된다.**

흐린 영상에서는 가까운 픽셀 사이의 급격한 밝기 변화가 약해질 수 있다. 그런 변화를 나타내는 원본 방향 $v_i$에서 $\sigma_i$가 작다면, 원본을 그 방향으로 크게 바꾸어도 센서 기록은 조금만 변한다. 따라서 관측값의 작은 차이가 원본의 세부 구조에서 비롯되었는지, 센서 잡음에서 비롯되었는지 구별하기 어렵다.

이에 **티호노프 정칙화**는 센서 기록과의 차이 $\|Ax-y\|^2$에 복원 신호에 대한 벌점 $\lambda\|Lx\|^2$을 더하여 다음 문제를 푼다.

$$
\widehat x_\lambda
=\text*{arg\,min}_x
\bigl\{\|Ax-y\|^2+\lambda\|Lx\|^2\bigr\},
\qquad \lambda>0.
$$

$L=I_n$이면 복원 벡터의 크기 자체에 벌점을 주며, 앞에서 다룬 Ridge와 같은 형태다. 영상 복원에서 $L$을 **인접 픽셀값의 차이를 계산하는 행렬**로 택하면, 이웃한 픽셀 사이에 큰 변화가 많은 복원에 더 큰 벌점이 붙는다. $\lambda$는 관측값을 얼마나 가깝게 맞출지와 벌점을 얼마나 강하게 적용할지를 조절한다. 이렇게 하면 작은 특잇값 방향에서 잡음을 크게 증폭시키는 복원을 억제할 수 있다. 벌점이 강해지면 실제 윤곽이나 질감도 함께 약해질 수 있다.

#### 티호노프 정칙화

표준 티호노프 정칙화는 $\|x\|^2$에 벌점을 준다. 더 일반적으로는 행렬 $L\in F^{q\times n}$을 정하여, $x$에서 벌점을 줄 성분이나 선형결합을 $Lx$로 지정할 수 있다. $A\in F^{m\times n}$, $b\in F^m$, $\lambda>0$에 대해 다음 문제를 생각하자.

$$
\min_{x\in F^n}\bigl\{\|Ax-b\|^2+\lambda\|Lx\|^2\bigr\}.
$$

$L=I_n$이면 표준형이다. 일반형도 두 항을 하나의 노름으로 묶으면 최소제곱문제가 된다.

$$
\|Ax-b\|^2+\lambda\|Lx\|^2
=
\left\|
\underbrace{\begin{pmatrix}A\\ \sqrt{\lambda}\,L\end{pmatrix}}_{\widetilde A}
x-
\underbrace{\begin{pmatrix}b\\0\end{pmatrix}}_{\widetilde b}
\right\|^2.
$$

따라서 최소제곱해는 항상 존재한다. 정규방정식 $\widetilde A^*\widetilde A x=\widetilde A^*\widetilde b$의 양변을 계산하면

$$
\begin{aligned}
\widetilde A^*\widetilde A
&=
\begin{pmatrix}A^*&\sqrt{\lambda}\,L^*\end{pmatrix}
\begin{pmatrix}A\\ \sqrt{\lambda}\,L\end{pmatrix}
=A^*A+\lambda L^*L,\\
\widetilde A^*\widetilde b&=A^*b.
\end{aligned}
$$

그러므로 일반형의 정규방정식은

$$
\boxed{(A^*A+\lambda L^*L)x=A^*b.}
$$

**해가 언제 유일한가?** 최소제곱해가 유일할 필요충분조건은 $\ker\widetilde A=\{0\}$이다. 그런데 $\lambda>0$이므로

$$
\widetilde A h=0
\iff
\begin{pmatrix}Ah\\\sqrt{\lambda}\,Lh\end{pmatrix}=0
\iff Ah=0\ \text{이고}\ Lh=0.
$$

따라서 $\ker\widetilde A=\ker A\cap\ker L$이고, **해가 유일할 필요충분조건은 $\ker A\cap\ker L=\{0\}$**이다.

이를 목적함수에서 직접 해석할 수도 있다. $0\ne h\in\ker A\cap\ker L$이면 모든 $t\in F$에 대해 $A(x+th)=Ax$이고 $L(x+th)=Lx$이다. 따라서 $x$가 최소해라면 $x+th$도 모두 최소해다. 표준형에서는 $L=I_n$이어서 $\ker L=\{0\}$이므로 $A$의 열이 종속이어도 해가 유일하다.

#### 정칙화 목적함수의 Hessian

실수행렬에 대해 티호노프 정칙화의 목적함수를

$$
f_\lambda(x)=\|Ax-b\|^2+\lambda\|Lx\|^2,\qquad \lambda>0
$$

이라 하자. $\|Lx\|^2=x^TL^TLx$이고 $L^TL$은 대칭행렬이므로

$$
\begin{aligned}
\nabla f_\lambda(x)
&=2A^T(Ax-b)+2\lambda L^TLx,\\
H_{f_\lambda}
&=2(A^TA+\lambda L^TL).
\end{aligned}
$$

$\nabla f_\lambda(x)=0$을 정리하면 06에서 얻은 정규방정식이 나온다. 또한 임의의 방향 $h$에 대해

$$
h^TH_{f_\lambda}h
=2\|Ah\|^2+2\lambda\|Lh\|^2\ge0
$$

이므로 목적함수는 볼록하다. 이 값이 $0$이 되려면 두 제곱항이 모두 $0$이어야 한다. 따라서 **Hessian이 양의 정부호일 필요충분조건은 $\ker A\cap\ker L=\{0\}$** 이다. 이 조건에서는 목적함수가 엄격볼록하고, 정규방정식의 해가 유일한 전역 최소점이다.

특히 $L=I_n$이면 헤시안의 이차형식에 $2\lambda\|h\|^2$가 더해진다. 따라서 기존 최소제곱이 평평했던 방향, 즉 $Ah=0$인 비영 방향에서도 정칙화 후에는 양의 곡률이 생긴다.

#### 절편을 벌점에서 제외하는 경우

Ridge 회귀는 티호노프 정칙화를 회귀계수 추정에 적용한 것이다. 관측이 $n\ge1$개이고 설명변수 행렬이 $X\in\mathbb R^{n\times p}$라고 하자. 절편을 $\alpha$, 기울기 계수벡터를 $\beta$라 하면, **기울기 계수에만 벌점을 주는 Ridge 회귀**는

$$
\min_{\alpha,\beta}
\bigl\{\|y-\alpha\mathbf1_n-X\beta\|^2+\lambda\|\beta\|^2\bigr\},
\qquad \lambda>0
$$

이다. 이를 06의 일반형으로 쓰려면

$$
A=[\,\mathbf1_n\ \ X\,],
\qquad x=\begin{pmatrix}\alpha\\\beta\end{pmatrix},
\qquad L=[\,0_{p\times1}\ \ I_p\,]
$$

로 두면 된다. $Lx=\beta$이므로 벌점에는 $\alpha$가 들어가지 않는다.

절편에 벌점을 주지 않아도 이 문제의 해는 유일하다. 실제로 $h=(a,u^T)^T$에 대해 $Lh=0$이면 $u=0$이다. 이때 $Ah=a\mathbf1_n$이므로 $Ah=0$까지 만족하려면 $a=0$이어야 한다. 따라서 $\ker A\cap\ker L=\{0\}$이다. **절편을 바꾸면 $Lx$는 그대로지만 예측값이 바뀌므로, 절편 방향도 데이터 적합항에서 결정된다.**

계산할 때는 $\bar y=\mathbf1_n^Ty/n$, $\bar x=X^T\mathbf1_n/n$으로 두고, $y_c=y-\bar y\mathbf1_n$, $X_c=X-\mathbf1_n\bar x^T$로 중심화할 수 있다. $\beta$를 고정하면 잔차합이 $0$이 되는 $\alpha=\bar y-\bar x^T\beta$에서 잔차제곱합이 최소다. 이를 대입하면 $\|y_c-X_c\beta\|^2+\lambda\|\beta\|^2$가 남으므로

$$
(X_c^TX_c+\lambda I_p)\widehat\beta_\lambda=X_c^Ty_c,
\qquad
\widehat\alpha_\lambda=\bar y-\bar x^T\widehat\beta_\lambda
$$

를 얻는다. 즉, **중심화한 자료에서 기울기 계수를 Ridge로 구하고, 원래 자료의 평균으로 절편을 복원한다.**

## 8.7. 인접행렬과 HITS

유향 간선 $i\to j$의 가중치를 $A_{ij}\ge0$에 둔다. 이진 인접행렬이면 $A\mathbf1$과 $A^T\mathbf1$은 각각 진출차수와 진입차수다. HITS에서 권위점수 $a$와 허브점수 $h$의 갱신 전 성분은 $h_i=\sum_jA_{ij}a_j$, $a_j=\sum_iA_{ij}h_i$이다. 전부 $1$로 시작하면 한 번의 곱은 차수 계산에 해당하고, 이후에는 상대 정점의 갱신된 점수가 반영된다.

권위 초기값 $a_0$에 대해

$$
h_{k+1}=\frac{Aa_k}{\|Aa_k\|},\qquad
a_{k+1}=\frac{A^Th_{k+1}}{\|A^Th_{k+1}\|}
=\frac{A^TAa_k}{\|A^TAa_k\|}
$$

이다. 마지막 등식에서 $\|Aa_k\|$가 분자와 분모에 공통으로 들어가 소거된다. 허브를 먼저 초기화하는 경우에는 같은 계산으로 $AA^T$의 거듭제곱법이 된다. $G=A^TA$의 고유값을 $\lambda_1>\lambda_2\ge\cdots\ge0$, 고유기저를 $v_i$라 하자. $a_0=\sum_i c_iv_i$, $c_1\ne0$이면

$$\lambda_1^{-k}G^ka_0=c_1v_1+\sum_{i>1} c_i(\lambda_i/\lambda_1)^kv_i.$$

정규화하면 $\text{sgn}(c_1)v_1$로 수렴한다. 나머지 항의 노름은 $(\lambda_2/\lambda_1)^k(\sum_{i>1}|c_i|^2)^{1/2}$ 이하이다. 허브 극한은 $Av_1/\sqrt{\lambda_1}$에 같은 부호를 붙인 값이다. 최대 고윳값이 중복되면 초기값의 최대 고유공간 투영이 방향을 결정한다. $A=0$이거나 $Aa_0=0$이면 첫 정규화부터 분모가 $0$이다. 최대 고유공간과의 초기 투영이 $0$이면 그 방향으로 수렴하지 않는다. 반복 종료에서는 $\|a_k-a_{k-1}\|<\epsilon$을 사용할 수 있으며, 수렴이 느린 경우에는 고유방정식 잔차 $\|Ga_k-(a_k^TGa_k)a_k\|$도 확인할 수 있다.

**세 정점 예제.** $A=\begin{pmatrix}0&1&1\\0&0&1\\0&0&0\end{pmatrix}$이면 $G$의 마지막 두 좌표 블록은 $\begin{pmatrix}1&1\\1&2\end{pmatrix}$, 첫 행과 첫 열은 $0$이다. 특성방정식 $\lambda^2-3\lambda+1=0$에서 최대값은 $(3+\sqrt5)/2$다. 첫 비영 방정식에서 $a_3=(\lambda_1-1)a_2$이므로 비음수 권위점수는 $a_3>a_2>a_1=0$이다.

**원문의 10개 페이지 예제.** 간선 목록에 있는 $5\to6$을 기준으로 $A_{56}=1$, $A_{55}=0$으로 두었다. 원문의 행렬은 이 두 원소가 뒤바뀌어 있었고, 아래의 수치는 간선 목록을 사용했을 때 재현된다.

$$
A=\begin{pmatrix}
0&1&0&0&1&0&0&1&0&0\\
0&0&0&0&1&0&0&0&0&0\\
0&0&0&1&0&0&0&0&0&0\\
0&0&0&0&1&0&0&0&0&0\\
0&0&0&0&0&1&0&0&0&0\\
0&0&0&0&0&0&1&0&0&1\\
0&0&0&0&0&0&0&1&0&1\\
0&0&0&0&0&0&0&0&1&0\\
0&0&0&0&0&0&0&0&0&0\\
1&0&0&0&0&0&0&0&0&0
\end{pmatrix}.
$$

$G_{ij}=\sum_\ell A_{\ell i}A_{\ell j}$는 $i,j$를 함께 가리키는 페이지의 수이며 대각은 진입차수다. $a_0=\mathbf1/\sqrt{10}$에서 $G\mathbf1=(1,3,0,1,5,1,2,5,1,4)^T$이므로 $a_1$은 이 벡터를 $\sqrt{83}$으로 나눈 것이다. 같은 갱신을 반복하고 고유분해로 극한을 확인하면 다음과 같다.

| 페이지 | $a_1$ | $a_5$ | $a_{10}$ | 극한 |
|---|---:|---:|---:|---:|
| 1 | 0.10976 | 0.00032 | 0.00000 | 0 |
| 2 | 0.32929 | 0.36374 | 0.36958 | 0.37027 |
| 3 | 0 | 0 | 0 | 0 |
| 4 | 0.10976 | 0.00032 | 0.00000 | 0 |
| 5 | 0.54882 | 0.66257 | 0.68138 | 0.68375 |
| 6 | 0.10976 | 0.00032 | 0.00000 | 0 |
| 7 | 0.21953 | 0.09993 | 0.08300 | 0.08083 |
| 8 | 0.54882 | 0.57003 | 0.56232 | 0.56123 |
| 9 | 0.10976 | 0.00032 | 0.00000 | 0 |
| 10 | 0.43906 | 0.30622 | 0.27574 | 0.27179 |

상위 두 고윳값은 약 $4.36233983,2.82578455$다. 극한 권위 순위의 상위 세 페이지는 $p_5,p_8,p_2$이며, 대응 허브벡터는 $h=Aa/\sqrt{4.36233983}$으로 계산한다. 유한 반복의 $0.00000$은 반올림이다. 점수는 링크 그래프에 의해 정의된다.

## 8.8. 선형 구조방정식과 충격 전파

### 8.8.1. DAG에서의 경로합과 공분산

$p$개 변수의 선형 구조방정식을 $x=Bx+\varepsilon$로 쓴다. 여기서는 $B_{ij}$가 $j\to i$의 계수다. §8.7 인접행렬의 행은 출발점을, 이 절의 계수행렬의 행은 도착점을 표시한다. DAG를 부모가 자식보다 앞서도록 위상정렬하면 $B$는 엄밀한 하삼각행렬이다. $(B^k)_{ij}$에 비영 항이 있으려면 $j$에서 $i$까지 첨자가 $k$번 엄격히 증가해야 한다. $p$개의 첨자에서 $p$번 증가할 수 없으므로 $B^p=0$이다. 따라서

$$
(I-B)\sum_{k=0}^{p-1}B^k=I-B^p=I,\qquad
x=(I-B)^{-1}\varepsilon=\sum_{k=0}^{p-1}B^k\varepsilon.
$$

행렬곱의 정의에 따라 $(B^{k+1})_{ij}=\sum_\ell B_{i\ell}(B^k)_{\ell j}$이다. 즉 길이 $k$의 경로 마지막에 $\ell\to i$를 붙이는 계산이다. $k=1$에서 출발해 귀납하면 $(B^k)_{ij}$는 길이 $k$의 유향 경로의 계수곱 합이다. DAG에서는 반복 정점이 있는 유향 보행이 존재하지 않는다. $B^0=I$는 길이 $0$인 자기 항을 나타낸다. 오차의 공분산이 $\Sigma_\varepsilon$이면

$$\Sigma_x=(I-B)^{-1}\Sigma_\varepsilon(I-B)^{-T}.$$

이 식은 $B,\Sigma_\varepsilon$에서 관측 공분산을 계산한다. 관측 공분산으로 그 두 값을 복원하려면 별도의 제약이 필요하다.

### 8.8.2. 개입과 관측 조건부 평균

노드 $j$를 $do(x_j=c)$로 개입하면 그 행의 구조방정식을 $x_j=c$로 교체한다. 나머지 방정식을 그대로 유지한다고 가정하고, $R$을 $j$를 제외한 첨자 집합이라 하면

$$
x_R=B_{RR}x_R+B_{Rj}c+\varepsilon_R,\qquad
x_R=(I-B_{RR})^{-1}(B_{Rj}c+\varepsilon_R).
$$

남은 부분그래프도 DAG이므로 역이 존재한다. 같은 $\varepsilon_R$에서 $c$를 $c+\delta$로 바꿀 때 반응은 $(I-B_{RR})^{-1}B_{Rj}\delta$이다.

**원문의 세 변수 예제.** $x_1=\varepsilon_1$, $x_2=b_{21}x_1+\varepsilon_2$, $x_3=b_{31}x_1+b_{32}x_2+\varepsilon_3$라 하면

$$
(I-B)^{-1}=
\begin{pmatrix}1&0&0\\b_{21}&1&0\\b_{31}+b_{32}b_{21}&b_{32}&1\end{pmatrix}
$$

이다. $B^2$에서 유일하게 남을 수 있는 원소가 $(3,1)$의 $b_{32}b_{21}$이므로 이 식을 얻는다. $do(x_1=c)$에서 $x_3=(b_{31}+b_{32}b_{21})c+b_{32}\varepsilon_2+\varepsilon_3$이다. 따라서 효과는 직접 경로와 간접 경로의 합이다.

관측에서 $x_j=c$로 조건화하면 나머지 오차의 조건부분포가 달라질 수 있다. 예를 들어 $U,\xi$가 독립인 표준정규이고 $x_1=U+\xi$, $x_2=U$라 하자. $E[x_2\mid x_1=c]=c/2$는 §8.4의 정규 선형 예측식에서 따른다. 첫 방정식을 $x_1=c$로 교체해도 $x_2=U$를 유지하면 개입 후 평균은 $0$이다. 관측과 개입을 연결할 때에는 잠재 교란, 측정오차, 피드백, 시간에 따른 구조변화에 관한 가정을 명시해야 한다.

### 8.8.3. 시계열 전파와 유한시간 증폭

$x_t=Ax_{t-1}+\varepsilon_t$를 반복 대입하면

$$x_{t+h}=A^hx_t+\sum_{j=0}^{h-1}A^j\varepsilon_{t+h-j}.$$

$h=1$에서 모형식이고, $h$의 식에 $A$를 곱하고 다음 오차를 더하면 $h+1$의 식을 얻는다. 현재 상태 $x_t$에 $\delta$를 추가하면 $h$시점 변화는 $A^h\delta$다. 첫 미래 오차 $\varepsilon_{t+1}$에 $\delta$를 추가하면 합에서 $t+h-j=t+1$, 즉 $j=h-1$인 항만 바뀌어 변화는 $A^{h-1}\delta$다. 이 비교에서는 다른 오차와 전이계수를 고정한다. 동시점 구조까지 포함한 $(I-B)x_t=\Phi x_{t-1}+\varepsilon_t$에서는 $A=(I-B)^{-1}\Phi$이므로 구조충격의 반응은 $A^{h-1}(I-B)^{-1}\delta$이다.

$\rho(A)<1$이면 05의 Jordan 블록 공식에서 $A^h\to0$이다. 유한시간 최대 증폭은 $\max_{\|\delta\|=1}\|A^h\delta\|=\sigma_1(A^h)$이다. 예를 들어 $A=\begin{pmatrix}1/2&4\\0&1/2\end{pmatrix}$는 두 고윳값이 $1/2$이지만 $\|Ae_2\|=\sqrt{16+1/4}>1$이다. $A^h=2^{-h}I+h2^{-(h-1)}(A-I/2)$는 장기적으로 $0$으로 간다. 이 계산은 주어진 전이식에서의 반응이다. 자료에서 전이식을 인과적으로 식별하는 데에는 추가 가정이 필요하다.

## 연습문제와 풀이

1. **RSS의 가정.** 정규성, 평균 $0$, 공분산 조건이 각각 어디에 쓰이는지 설명하라.  
   **풀이.** $E[\mathrm{RSS}\mid X]=\text{tr}(M_X\Sigma_X)+\|M_X\mu_X\|^2$이다. 평균항이 사라질 정확한 조건은 $M_X\mu_X=0$이다. $\Sigma_X=\sigma^2I$이면 대각합이 $\sigma^2(n-r(X))$가 된다. 정규오차를 가정하면 직교좌표의 독립 표준정규 제곱합으로 카이제곱 분포를 얻는다.

2. **FWL의 두 증명.** 정사영과 블록 소거로 각각 증명하라.  
   **풀이.** 첫 방법은 $y-X\beta$를 $Z$의 열공간과 그 직교여공간에 분해해 $\gamma$를 먼저 최소화한다. 잔차화한 목적함수에서는 $M_Z^TM_Z=M_Z$이므로 $X^TM_ZX\beta=X^TM_Zy$이다. 둘째 방법은 첫 블록식에서 $\gamma=(Z^TZ)^{-1}Z^T(y-X\beta)$를 구해 두 번째 식에 대입한다. 좌변이 $X^T[I-Z(Z^TZ)^{-1}Z^T]X\beta$이고 우변은 같은 괄호를 $y$에 적용한 결과이므로 동일한 식이다.

3. **PCA와 저계수 근사.** 두 문제가 같은 선택으로 최적값을 달성함을 보여라.  
   **풀이.** 정규직교열 $Q$에 대해 설명분산 합은 $\|X_cQ\|_{\mathrm F}^2/(n-1)$이다. 행별 직교분해에서 이 양을 최대화하는 것은 $\|X_c-X_cQQ^T\|_{\mathrm F}^2$를 최소화하는 것과 동치다. $Q=V_k$에서 복원행렬은 절단 SVD이고, 06의 정리에 의해 직교사영 형태로 제한하지 않은 모든 계수 $k$ 이하 행렬 중에서도 최적이다.

4. **DAG 경로합과 식별.** $(I-B)^{-1}$의 유한 전개와 인과 식별의 관계를 설명하라.  
   **풀이.** 위상정렬에서 $p$차 엄밀한 하삼각행렬이므로 $B^p=0$이다. 유한 기하합에 $I-B$를 곱하면 $I$이고, 행렬곱을 전개하면 각 항은 해당 길이 경로의 계수곱이다. 이 계산에서는 $B$가 주어져 있다. 관측 공분산만으로 $B$를 복원하는 문제는 별도의 식별 조건에 의존한다.

## 참고문헌

- University of Houston, *Econometrics I* (2018), Frisch–Waugh 정리의 정사영 증명. [University of Houston 강의 노트](https://www.uh.edu/~bsorense/FrischWaugh.pdf)
- Jon M. Kleinberg (1999), *Authoritative Sources in a Hyperlinked Environment*, JACM 46(5), 604–632. [저자 공개본](https://www.cs.cornell.edu/home/kleinber/auth.pdf)
- Gilbert Strang, MIT 18.06, *Linear Algebra*. [MIT OpenCourseWare](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)
