# 선형대수학 01 — 대수구조·벡터공간·행렬과 행렬식
TODO: 개념 추가: 여공간과 몫공간 

항등식과 증명은 별도 언급이 없으면 유한차원에서 다룬다. 전치 $A^T$를 사용하는 통계·미적분 절은 실수 행렬을 가정하며, 복소수 내적에 관련된 공식은 켤레전치 $A^*$를 사용한다.

## 1. 대수구조와 벡터공간

**공통 표기.** 유한차원 벡터공간, 체 $F=\mathbb R$ 또는 $\mathbb C$를 기본으로 한다. 벡터는 열벡터이며 $A^*=\overline A^T$이다. 실수에서는 $A^*=A^T$이다. 내적은 두 번째 인수에 선형인 $\langle u,v\rangle=u^*v$를 사용한다. $r(A)=\operatorname{rank}A$, $\operatorname{Col}(A)=\operatorname{im}A$로 쓴다.

대수학(algebra)은 집합과 그 위의 연산을 연구하는 학문이다. 집합과 연산이 주어지면 그 구조를 정의하는 공리를 만족하는지 확인한다. 예를 들어 정수 $\mathbb Z$는 덧셈과 곱셈이 주어져 있으며, 덧셈에 대한 항등원 $0$과 역원 $-a$가 존재하고, 곱셈에 대한 항등원 $1$이 존재하며, 분배법칙이 성립한다. 따라서 $\mathbb Z$는 환이다.

### 1.1. 대수구조 (Algebraic structure)

**정의.** 집합과 그 위에 주어진 연산들이 특정 공리를 만족하면 대수구조를 이룬다. 이항연산은 $S\times S\to S$인 함수다. 닫힘은 이 함수의 공역이 $S$라는 뜻이다.

| 구조 | 조건 |
|---|---|
| 반군 (semigroup) | 결합법칙을 만족하는 이항연산 |
| 모노이드 (monoid) | 항등원을 가진 반군 |
| 군 (group) | 모든 원소가 역원을 가진 모노이드 |
| 아벨군 (abelian group) | 교환법칙을 만족하는 군 |
| 환 (ring) | 덧셈에 대한 아벨군, 결합적인 곱셈, 분배법칙. 여기서는 곱셈 항등원도 가정한다. |
| 가환환 (commutative ring) | 곱셈이 가환인 환 |
| 나눗셈환 (division ring) | $1\ne0$이며 모든 영이 아닌 원소가 곱셈 역원을 가지는 환 |
| 체 (field) | 가환인 나눗셈환 |
| 가군 (module) | 환 위의 스칼라배가 주어진 아벨군 |
| 벡터공간 (vector space) | 체 위의 가군 |

행렬의 덧셈과 곱셈이 성립하는 이유는 원소가 반드시 실수이기 때문이 아니라, 원소들의 연산이 필요한 결합법칙과 분배법칙을 만족하기 때문이다. 예컨대 $\mathbb R[t]$ 위의 행렬에서도 곱셈의 결합법칙이 성립한다. 단, 일반 환에서는 가역성이나 계수에 관한 체 위의 정리를 그대로 적용할 수 없으며, 비가환 환에서는 통상적 행렬식 공식도 주의해야 한다.

#### 1.1.1. 대수구조의 공리와 연산의 의미

집합 $S$의 이항연산 $\star$에 대해 다음 성질은 서로 다른 조건이다.

| 공리 | 형식적 표현 |
|---|---|
| 닫힘 | $\star:S\times S\to S$ |
| 결합법칙 | $(a\star b)\star c=a\star(b\star c)$ |
| 교환법칙 | $a\star b=b\star a$ |
| 항등원 | $e\star a=a\star e=a$ |
| 역원 | $a\star a^{-1}=a^{-1}\star a=e$ |

항등원이 둘 있다고 가정하면 $e=e\star e'=e'$이므로 유일하다. 결합법칙 아래 두 역원 $b,c$가 있으면 $b=b\star e=b\star(a\star c)=(b\star a)\star c=c$이므로 역원도 유일하다. 역원은 반드시 닫힌 연산과 항등원에 상대적으로 정의해야 한다. 예를 들어 정수 덧셈의 역원은 $-a$이고, 실수의 영이 아닌 원소의 곱셈 역원은 $1/a$이다.

군은 역원이 존재하지만 곱셈이 가환이라는 보장은 없다. $GL_n(F)$은 행렬곱에 관한 군이고 $n\ge2$일 때 일반적으로 가환이 아니다. $M_n(F)$는 덧셈과 곱셈을 갖는 환이지만 특이행렬이 있기 때문에 체가 아니다.

TODO:	\(M_n(F)\)가 체가 아닌 이유에 대한 설명 불충분

#### 1.1.2. 행렬 원소가 수일 필요가 없는 이유

| 원소의 집합 | 대수구조 | 행렬 연산에서 주의할 점 |
|---|---|---|
| $\mathbb Z$ | 가환환 | 역행렬 원소가 정수로 남으려면 추가 조건이 필요하다. |
| $\mathbb R,\mathbb C$ | 체 | 유한차원 선형대수의 기본정리를 적용할 수 있다. |
| $\mathbb R[t]$ | 가환환 | 다항식 행렬의 곱은 정의되지만 일반적으로 다항식 역행렬은 존재하지 않는다. |
| $C([0,T],\mathbb R)$ | 가환환 | 연산은 점별로 정의된다. 각 시점의 역행렬 존재 여부를 확인한다. |
| 선형 미분연산자 | 합성과 덧셈을 가진 비가환 연산자 대수 | 미분연산자와 함수의 곱셈 연산자 사이에 교환법칙이 성립하지 않는다. |

예를 들어 두 번 미분 가능한 함수 $p(t)$에 대해 $A(t)=\begin{pmatrix}p(t)&p'(t)\\p''(t)&1\end{pmatrix}$는 각 시점에서 실수 행렬이며, 함수의 관점에서도 연속성 등 필요한 조건 아래 점별 행렬곱이 정의된다. $p'(t)$라는 기호는 행렬 원소가 어떤 방법으로 얻어졌는지를 나타낼 뿐이며 행렬곱 자체를 변경하지 않는다. 반면 $D=d/dt$를 원소로 쓰는 경우에는 $D(tf)=f+tDf$이므로 $D\circ M_t\ne M_t\circ D$이다. 이 경우 행렬곱에서 인수의 순서를 변경하면 안 된다.

### 1.2. 벡터공간 (Vector space)

**정의.** 체 $F$와 집합 $V$에 덧셈 $V\times V\to V$ 및 스칼라배 $F\times V\to V$가 주어졌다고 하자. 다음을 만족하면 $V$를 $F$-벡터공간이라 한다.

- $(V,+)$는 아벨군이다.
- $a(bv)=(ab)v$, $1v=v$이다.
- $a(u+v)=au+av$, $(a+b)v=av+bv$이다.

모든 $u,v\in V$, $a,b\in F$에 대해 성립해야 한다. 항등원, 역원, 두 분배법칙은 독립적으로 확인해야 할 조건이다.

**예제.** $F^n$, $M_{m\times n}(F)$, 차수가 $d$ 이하인 다항식 공간 $F[t]_{\le d}$, 연속함수 공간 $C([0,1],\mathbb R)$은 각각 통상적 덧셈과 스칼라배 아래 벡터공간이다. 벡터가 반드시 방향과 크기를 가진 기하학적 화살표일 필요는 없다.

복소벡터 $z\in\mathbb C^n$은 $z=a+ib$ ($a,b\in\mathbb R^n$)로 유일하게 표현하며 $\bar z=a-ib$이다. 켤레는 $\overline{u+v}=\bar u+\bar v$, $\overline{cu}=\bar c\bar u$, $\overline{\bar u}=u$를 만족한다. 행렬도 성분별로 켤레를 취하며 $\overline{AB}=\bar A\bar B$, $\overline{A^T}=(\bar A)^T$이다. $\bar A=A$는 실수 행렬일 때에만 성립한다.

**반례.** $k(x,y)=(k^2x,k^2y)$라는 스칼라배를 정의하면 $(1+1)v=4v$이지만 $1v+1v=2v$이므로 영이 아닌 $v$에 대해 분배법칙이 실패한다.

#### 1.2.1. 벡터공간 공리의 기본 따름정리

덧셈의 항등원을 $0_V$, 체의 항등원을 $0_F$, $1_F$라 쓰면 서로 다른 구조에 속하는 원소임이 분명해진다.

**정리.** $0_Fv=0_V$, $a0_V=0_V$, $(-1)v=-v$, $av=0_V\implies a=0_F\text{ 또는 }v=0_V$이다.

**증명.** $(0_F+0_F)v=0_Fv+0_Fv$에서 양변에 $-(0_Fv)$를 더하면 첫 식을 얻는다. $a(0_V+0_V)=a0_V+a0_V$에 같은 논리를 적용하면 둘째 식을 얻는다. $(1_F+(-1_F))v=0_V$에서 $v+(-1_F)v=0_V$이므로 셋째 식이 성립한다. $a\ne0$일 때 $av=0_V$의 양변에 $a^{-1}$을 스칼라배하면 $v=0_V$이다. $\square$

벡터공간이라는 개념은 연산의 구조를 지정할 뿐, 거리·각도·순서·곱셈까지 자동으로 부여하지 않는다. 예를 들어 다항식 공간에서도 덧셈과 스칼라배는 가능하지만 두 다항식의 곱은 주어진 차수 제한을 벗어날 수 있다. 노름과 내적은 뒤에서 별도로 도입한다.

#### 1.2.2. 구체적 벡터공간의 비교

$F^n$의 좌표별 덧셈과 스칼라배는 $(u+v)_i=u_i+v_i$, $(cv)_i=cv_i$이다. 벡터가 동일하다는 것은 모든 좌표가 동일하다는 뜻이다. $M_{m\times n}(F)$에서도 각 성분별로 같은 연산을 정의한다. 다항식 공간에서는 $(p+q)(t)=p(t)+q(t)$, $(cp)(t)=cp(t)$이다. 따라서 함수도 벡터공간의 원소가 된다. 예를 들어 미분방정식 $y''+y=0$을 만족하는 해 전체는 $\operatorname{span}(\cos t,\sin t)$라는 벡터공간이다. 비동차 방정식 $y''+y=1$의 해 전체는 영함수를 포함하지 않으므로 벡터공간이 아닌 아핀공간이다.

### 1.3. 부분공간과 선형생성

**정의.** $W\subseteq V$가 제한된 연산 아래 벡터공간이면 부분공간 (subspace)이다.

**정리.** $W$가 부분공간일 필요충분조건은 $W\ne\varnothing$이고 모든 $u,v\in W$, $a,b\in F$에 대해 $au+bv\in W$인 것이다.

**증명.** 필요성은 닫힘으로부터 즉시 따른다. 충분성을 보이기 위해 $w\in W$를 취하면 $0w+0w=0\in W$이다. $a=b=1$로 덧셈, $b=0$으로 스칼라배, $a=-1,b=0$으로 역원의 닫힘을 얻는다. 나머지 공리는 $V$에서 상속된다. $\square$

**정의.** $S\subseteq V$의 선형생성 (span)은 유한 선형결합 전체다.

$$\operatorname{span}S=\left\{\sum_{i=1}^k a_i v_i:k\ge0,\ a_i\in F,\ v_i\in S\right\}.$$

빈 합은 $0$으로 정의한다. 따라서 $\operatorname{span}\varnothing=\{0\}$이다. 선형결합의 합과 스칼라배는 다시 선형결합이므로 span은 부분공간이다. $S$를 포함하는 모든 부분공간은 모든 유한 선형결합을 포함하므로 span은 $S$를 포함하는 가장 작은 부분공간이다.

#### 1.3.1. 선형생성과 부분공간의 실제 판정

예를 들어 $S=\{(1,0)^T,(0,1)^T\}$이면 $\operatorname{span}S=\{(a,b)^T:a,b\in\mathbb R\}=\mathbb R^2$이다. 반대로 $S=\{(1,1)^T\}$이면 $\operatorname{span}S=\{(a,a)^T:a\in\mathbb R\}$는 원점을 지나는 직선이다. $\{(a,b)^T:a+b=1\}$은 원점을 포함하지 않으므로 부분공간이 아니다.

행렬 $A=[a_1\ \cdots\ a_n]\in F^{m\times n}$에 대해 $\operatorname{span}\{a_1,\ldots,a_n\}$은 $Ax$ 형태의 벡터 전체와 같다. 벡터 $b$가 이 span의 원소인지 판정하기 위해서는 $Ax=b$의 해가 존재하는지 확인하면 된다. 이 연결은 다음 장의 열공간 및 연립방정식으로 이어진다.

임의 개수의 부분공간들의 교집합은 부분공간이다. 각 부분공간에 동시에 속하는 원소들을 선형결합하면 여전히 각 부분공간에 속하기 때문이다. 합집합은 일반적으로 부분공간이 아니다. 예를 들어 $x$축과 $y$축의 합집합에는 각각 $e_1,e_2$가 있지만 $e_1+e_2$는 없다.

### 1.4. 선형독립, 기저, 차원

**정의.** 벡터 목록 $(v_1,\ldots,v_k)$가 선형독립 (linearly independent)이라는 것은

$$\sum_{i=1}^k a_iv_i=0\implies a_1=\cdots=a_k=0$$

이라는 뜻이다. 그렇지 않으면 선형종속이다. 종속이면 영이 아닌 계수 $a_j$가 존재하고 $v_j=-\sum_{i\ne j}(a_i/a_j)v_i$로 나타낼 수 있다. 역도 성립한다.

**정의.** 선형독립이면서 $V$를 생성하는 목록을 기저 (basis)라 한다.

**정리 (기저 표현의 유일성).** 기저 $B=(v_1,\ldots,v_n)$에 대해 모든 $v\in V$는 유일하게 $v=\sum_i a_iv_i$로 표현된다.

**증명.** 생성 조건으로 존재하고, 두 표현의 차에 선형독립을 적용하면 각 계수가 같다. $\square$

**정리 (교환 보조정리).** $n$개 벡터가 $V$를 생성할 때 선형독립인 벡터의 수는 $n$을 초과할 수 없다.

**증명.** 독립인 $u_1$을 생성 목록으로 표현한다. 적어도 한 계수가 영이 아니므로 그 생성 벡터를 $u_1$으로 교체해도 생성 성질이 유지된다. 다음 $u_2$는 $u_1$만의 선형결합일 수 없어 남은 생성 벡터 하나를 교체할 수 있다. 이를 반복하면 최대 $n$개의 독립 벡터를 교체할 수 있다. $n+1$번째 독립 벡터는 이미 생성하는 $n$개 벡터의 결합이어서 모순이다. $\square$

두 기저에 이 결과를 양방향 적용하면 크기가 같다. 따라서 유한차원에서 기저 원소 수 $\dim V$가 잘 정의된다. 독립 목록에 span 밖의 벡터를 추가하는 방법으로 기저를 확장할 수 있으며, 생성 목록에서는 종속 벡터를 제거하여 기저를 추출할 수 있다.

**예제.** $\dim F^n=n$, $\dim M_{m\times n}(F)=mn$, $\dim F[t]_{\le d}=d+1$이다. 대칭 실수 $n\times n$ 행렬의 공간은 대각원소와 하삼각 원소를 자유롭게 선택할 수 있어 차원이 $n(n+1)/2$이다.

**정의 (정규화 기저와 정규직교기저).** 노름이 주어진 공간에서 모든 기저벡터의 노름이 1이면 단위벡터로 이루어진 기저다. 내적공간에서 서로 다른 기저벡터가 직교하면 직교기저, 두 조건을 동시에 만족하면 정규직교기저다.

$$\langle b_i,b_j\rangle=\delta_{ij}.$$

예를 들어 표준기저는 유클리드 내적 아래 정규직교기저다. 단위벡터라는 뜻의 unit vector와 어떤 공간에 수직이라는 뜻의 normal vector는 구별한다.

#### 1.4.1. 기저 확장 및 추출의 상세한 증명

$B=(v_1,\ldots,v_n)$가 $V$의 기저라 하자. 독립 목록 $(u_1,\ldots,u_k)$에서 $k<n$이면 그 span은 $V$ 전체일 수 없다. 만약 전체라면 $n$개의 독립 벡터 $v_1,\ldots,v_n$을 $k$개의 생성벡터로 표현하는 상황이 되어 교환 보조정리에 모순이다. 따라서 span 밖의 $u_{k+1}$을 고를 수 있다. 새 목록의 종속관계에서 $u_{k+1}$의 계수가 0이 아니라면 기존 span에 속하는 모순이 발생한다. 계수가 0이면 나머지 계수도 독립성에 의해 0이다. 이를 반복하면 $n$개 독립 목록이 되고 span은 $V$이다.

반대로 생성 목록 중 종속인 벡터는 다른 벡터들의 선형결합으로 나타낼 수 있다. 그 벡터를 제거해도 생성 공간이 변하지 않는다. 더 이상 종속관계가 존재하지 않을 때까지 반복하면 기저를 얻는다. 이 과정은 행렬의 열 피벗을 통한 기저 추출의 이론적 근거다.

**표준기저.** $F^n$에서 $e_i$는 $i$번째 성분만 1인 벡터다. $I_n=[e_1\ \cdots\ e_n]$, $e_i^*e_j=\delta_{ij}$이고, $x=\sum_i x_ie_i$, $e_i^*x=x_i$이다. 행렬공간의 표준기저 $E_{ij}=e_ie_j^*$는 $(i,j)$ 성분만 1이다. 따라서 모든 행렬은 $A=\sum_{i,j}a_{ij}E_{ij}$로 유일하게 표현된다. 이 성질로 $M_{m\times n}(F)$의 차원 $mn$이 확인된다.

#### 1.4.2. 좌표 계산 예제

$b_1=(1,1)^T$, $b_2=(1,-1)^T$이면 $a b_1+b b_2=0$으로부터 $a+b=a-b=0$이므로 $a=b=0$이다. 따라서 두 벡터는 $\mathbb R^2$의 기저다. $(3,1)^T=2b_1+b_2$이므로 이 기저에서의 좌표는 $(2,1)^T$이다. 벡터 자체와 그 좌표 표현은 구별한다.

### 1.5. 부분공간의 합과 직합

부분공간 $U,W\subseteq V$에 대해 $U+W=\{u+w:u\in U,w\in W\}$이며, 이는 합집합과 다르다.

**정리.** $U+W$의 모든 원소가 유일하게 $u+w$로 표현될 필요충분조건은 $U\cap W=\{0\}$이다. 이때 $U\oplus W$로 표기한다.

**증명.** $u+w=u'+w'$이면 $u-u'=w'-w\in U\cap W$이므로 교집합이 영공간이면 표현이 유일하다. 반대로 $z\in U\cap W$이면 $z=z+0=0+z$이므로 유일성으로 $z=0$이다. $\square$

**차원 공식.** $\dim(U+W)=\dim U+\dim W-\dim(U\cap W)$이다. 교집합의 기저를 $(c_1,\ldots,c_k)$라 하고 각각 $(c_i,u_j)$, $(c_i,w_l)$로 확장한다. 합공간은 $(c_i,u_j,w_l)$가 생성한다. 독립성을 보이기 위해

$$\sum_i a_ic_i+\sum_j b_ju_j+\sum_l d_lw_l=0$$

이라 두면 $\sum_l d_lw_l=-\sum_i a_ic_i-\sum_j b_ju_j\in U\cap W$이다. 따라서 어떤 $e_i$에 대해 $\sum_l d_lw_l=\sum_i e_ic_i$이다. $W$의 기저의 독립성으로 $d_l=e_i=0$, 이어 $U$의 기저의 독립성으로 $a_i=b_j=0$이다. 따라서

$$\dim(U+W)=k+(\dim U-k)+(\dim W-k)=\dim U+\dim W-k.\quad\square$$

세 개 이상의 공간에서는 쌍별 교집합이 영공간이라는 것만으로 직합이 보장되지 않는다. 예컨대 $\mathbb R^2$에서 $\operatorname{span}(e_1)$, $\operatorname{span}(e_2)$, $\operatorname{span}(e_1+e_2)$는 쌍별 교집합이 영공간이지만 직합은 아니다. 일반적인 판정은 $\sum_i u_i=0\implies u_i=0$이다.

외부 직합 $U\oplus W$는 순서쌍에 성분별 연산을 부여한 공간이다. 내부 직합에서는 $(u,w)\mapsto u+w$가 동형사상이 된다.

#### 1.5.1. 유한개 부분공간의 직합에 대한 동치 정리

$W_1,\ldots,W_k\subseteq V$에 대해 다음 조건들은 동치다.

1. $W_1+\cdots+W_k$의 모든 원소의 분해가 유일하다.
2. $\sum_i w_i=0,w_i\in W_i$이면 모든 $w_i=0$이다.
3. 모든 $i$에 대해 $W_i\cap\sum_{j\ne i}W_j=\{0\}$이다.
4. $\dim(W_1+\cdots+W_k)=\sum_i\dim W_i$이다 (유한차원).

**증명.** (1)에서 영벡터를 택하면 (2)다. (2)를 가정하고 두 분해의 차를 취하면 (1)을 얻는다. (2)에서 $x\in W_i\cap\sum_{j\ne i}W_j$이면 $x-\sum_{j\ne i}w_j=0$이므로 $x=0$이다. 반대로 (3)에서 $\sum_j w_j=0$이면 각 $w_i=-\sum_{j\ne i}w_j$이므로 $w_i=0$이다. 각 공간의 기저를 이어 붙인 목록은 항상 합공간을 생성한다. 목록이 독립일 때에만 목록의 크기와 합공간의 차원이 같고, 그 독립성은 (2)와 동치다. $\square$

**직합이지만 직교하지 않는 예.** $U=\operatorname{span}(1,0)^T$, $W=\operatorname{span}(1,1)^T$이면 $(a,b)^T=(a-b)(1,0)^T+b(1,1)^T$가 유일하므로 $\mathbb R^2=U\oplus W$이다. 그러나 생성벡터들의 내적은 1이다. 따라서 직합과 직교직합은 서로 다른 개념이다.

세 공간 $U_1=\operatorname{span}e_1$, $U_2=\operatorname{span}e_2$, $U_3=\operatorname{span}(e_1+e_2)$는 쌍별 교집합이 영공간이지만 $U_2+U_3=\mathbb R^2$이므로 $U_1\cap(U_2+U_3)=U_1$이다. 합공간의 차원도 2로 개별 차원의 합 3과 다르다.

#### 1.5.2. 내부 직합, 외부 직합, 불변부분공간

외부 직합을 $\{(w_1,\ldots,w_k):w_i\in W_i\}$로 정의한다. 덧셈과 스칼라배는 각 좌표별로 연산한다. 유한개의 공간에서는 곱집합과 동일하지만 무한 가족의 대수적 직합은 유한개의 비영 좌표만 허용한다. 내부 직합은 하나의 주변 공간 $V$ 안에서 부분공간들의 합이 유일한 경우다.

선형사상 $T$가 각 $W_i$를 불변하게 한다는 것은 $T(W_i)\subseteq W_i$라는 뜻이다. $V=\bigoplus_iW_i$이고 각 $W_i$가 불변이면 각 기저를 이어 붙인 기저에서 $[T]=\operatorname{diag}([T|_{W_1}],\ldots,[T|_{W_k}])$이다. 각 기저벡터의 상이 자기 부분공간 밖의 좌표를 갖지 않기 때문이다. 이는 직합의 추상 개념이 블록 대각행렬로 표현되는 이유다. 반대로 블록 대각행렬이면 각 좌표 블록의 공간이 불변이다.

## 2. 선형사상과 행렬의 연결

### 2.1. 선형사상 (Linear map)

벡터공간 $V,W$ 사이의 함수 $T:V\to W$가 $T(au+bv)=aT(u)+bT(v)$를 만족하면 선형사상이다. $\ker T=\{v:T(v)=0\}$, $\operatorname{im}T=\{T(v):v\in V\}$는 각각 영공간과 치역이다.

**부분공간의 증명.** $u,v\in\ker T$이면 $T(au+bv)=a0+b0=0$이다. $y=T(u),z=T(v)$이면 $ay+bz=T(au+bv)\in\operatorname{im}T$이다. 두 집합 모두 영벡터를 포함하므로 부분공간이다.

### 2.2. 기저와 행렬표현

$B=(v_1,\ldots,v_n)$, $C=(w_1,\ldots,w_m)$를 각각 $V,W$의 순서 있는 기저라 하자. $T(v_j)=\sum_i a_{ij}w_i$로 두면 $A=[T]_{C\leftarrow B}=(a_{ij})$이다.

$$v=\sum_j x_jv_j\implies T(v)=\sum_i\left(\sum_j a_{ij}x_j\right)w_i\implies [T(v)]_C=A[v]_B.$$

따라서 행렬곱은 선형사상의 합성을 나타낸다. $[S\circ T]=[S][T]$이다. 같은 공간에서 기저를 바꾸는 가역행렬 $P$의 열이 새 기저의 기존 좌표이면 $A_{\mathrm{new}}=P^{-1}AP$이다.

### 2.3. 계수–영차원 정리 (Rank–nullity theorem)

**정리.** $\dim V=\dim\ker T+\dim\operatorname{im}T$이다.

**증명.** $\ker T$의 기저 $(u_1,\ldots,u_k)$를 $V$의 기저 $(u_1,\ldots,u_k,v_1,\ldots,v_{n-k})$로 확장한다. 임의의 $x=\sum_i a_iu_i+\sum_j b_jv_j$에 대해

$$T(x)=\sum_j b_jT(v_j).$$

따라서 $(T(v_j))$는 치역을 생성한다. 또한

$$\sum_j b_jT(v_j)=0\implies\sum_j b_jv_j\in\ker T\implies\sum_j b_jv_j=\sum_i c_iu_i.$$

전체 기저의 독립성으로 모든 $b_j=0$이다. 따라서 치역의 차원은 $n-k$이다. $\square$

행렬 $A\in F^{m\times n}$은 $x\mapsto Ax$를 나타낸다. $r(A)=\dim\operatorname{Col}(A)$, $\operatorname{nullity}(A)=n-r(A)$이다. 행계수와 열계수는 같다. 실제로 가역인 행 연산을 통해 $R=EA$를 행사다리꼴로 만들면 행공간의 차원은 변하지 않고 열공간은 가역사상 $E$에 의해 동형이다. $R$의 비영행 개수와 피벗 열 개수는 같은 $r$이므로 두 계수가 같다.

$$Ax=b\text{가 풀림}\iff b\in\operatorname{Col}(A)\iff r([A\mid b])=r(A).$$

해 $x_0$가 하나 존재하면 전체 해집합은 $x_0+\ker A$이다. 실제로 $Ax=b\iff A(x-x_0)=0$이다. 유일해는 일관성과 $\ker A=\{0\}$가 동시에 성립할 때 존재한다.

**계수의 곱 부등식.**

$$\operatorname{im}(AB)=A(\operatorname{im}B)\subseteq\operatorname{im}A\implies r(AB)\le\min(r(A),r(B)).$$

$A:m\times n$, $B:n\times p$에서 $A$를 $\operatorname{im}B$로 제한하고 계수–영차원 정리를 적용하면

$$r(AB)=r(B)-\dim(\operatorname{im}B\cap\ker A)\ge r(A)+r(B)-n.$$

## 3. 행렬의 기본 연산

### 3.1. 용어정리

* **성분(element)**: 행렬 안에 배열된 구성원 (수, 원소)
* **행(row)**: 행렬의 가로줄
* **열(column)**: 행렬의 세로줄
* **$m \times n$ 행렬**: $m$개의 행과 $n$개의 열로 이루어진 행렬

* **주대각선(main diagonal)**: 행렬의 왼쪽 위에서 오른쪽 아래로 가는 선
* **대각성분(diagonal element)**: 주대각선에 걸치는 항
* **영행렬(zero matrix)**: 모든 성분이 0인 행렬
* **전치행렬(transpose matrix)**: $A = (a_{ij})$에 대하여 $A^T = (a_{ji})$
* **대칭행렬(symmetric matrix)**: $A^T = A$인 행렬
* **계수(rank)**: 행렬의 선형독립인 행(또는 열)의 최대 개수
* **정사각행렬(square matrix)**: 행의 개수와 열의 개수가 같은 행렬
* **단위행렬(identity matrix)**: 모든 대각성분이 1이고, 그 외의 성분은 0인 정사각행렬

### 3.2. 행렬의 연산

#### 3.2.1. 덧셈과 뺄셈

$m \times n$ 행렬 $A = (a_{ij})$, $B = (b_{ij})$에 대해

$$A \pm B = (a_{ij} \pm b_{ij})$$

#### 3.2.2. 상수배

상수 $c$에 대하여

$$cA = (ca_{ij})$$

#### 3.2.3. 곱셈

$m \times n$ 행렬 $A = (a_{ij})$, $n \times r$ 행렬 $B = (b_{jk})$일 때

$$AB = (c_{ik}), \quad c_{ik} = \sum_{j=1}^{n} a_{ij}b_{jk}$$

**주의.** 일반적으로 $AB\ne BA$이다. 정사각행렬에서 $A^2=AA$이며 $A^TA$와는 다르다.

**결합법칙의 성분별 증명.** 곱이 정의되는 크기에서

$$
\begin{aligned}
((AB)C)_{il}&=\sum_k\left(\sum_j a_{ij}b_{jk}\right)c_{kl}\\
&=\sum_j a_{ij}\left(\sum_k b_{jk}c_{kl}\right)=(A(BC))_{il}.
\end{aligned}
$$

따라서 $(AB)C=A(BC)$이다. 분배법칙도 같은 방식으로 성분별 전개하여 얻는다.

## 4. 연립일차방정식

### 4.1. 행렬의 표현

예를 들어,

$$
\begin{cases}
x + 2y = 5 \\
2x + 3y = 8
\end{cases}
$$

는 행렬 방정식으로

$$
\begin{pmatrix}
1 & 2 \\
2 & 3
\end{pmatrix}
\begin{pmatrix}
x \\ y
\end{pmatrix}
= \begin{pmatrix}
5 \\ 8
\end{pmatrix}
$$

으로 표현된다.

### 4.2. 가우스–조던 소거법 (Gauss–Jordan elimination)

기본 행 연산은 $R_i\leftrightarrow R_j$, $R_i\leftarrow cR_i$ ($c\ne0$), $R_i\leftarrow R_i+cR_j$ ($i\ne j$)이다. 각각 가역인 기본행렬을 왼쪽에서 곱하는 것과 같다. 따라서 $Ax=b\iff EAx=Eb$이다.

**정의.** 기약행사다리꼴(RREF)은 영행이 아래에 있고, 각 비영행의 첫 비영성분(피벗)이 1이며, 아래 행의 피벗은 위 행의 피벗보다 오른쪽에 있고, 피벗이 있는 열의 나머지 성분이 모두 0인 행렬이다. 자유변수가 있으면 피벗변수를 자유변수로 표현한다. $[0\ \cdots\ 0\mid c]$ ($c\ne0$)인 행이 나타나면 해가 없다.

**예제.**

$$
\left[\begin{array}{cc|c}1&2&5\\2&3&8\end{array}\right]
\to\left[\begin{array}{cc|c}1&2&5\\0&-1&-2\end{array}\right]
\to\left[\begin{array}{cc|c}1&2&5\\0&1&2\end{array}\right]
\to\left[\begin{array}{cc|c}1&0&1\\0&1&2\end{array}\right].
$$

따라서 $(x,y)=(1,2)$이다. 일반적으로 수치 계산에서는 역행렬을 명시적으로 계산하기보다 소거법이나 행렬분해를 이용한다.

### 4.3. 역행렬 이용

연립일차방정식 $AX = B$에서 $A$의 역행렬 $A^{-1}$이 존재하면

$$X = A^{-1}B$$

예:

$$
\begin{pmatrix}
1 & 2 \\
2 & 3
\end{pmatrix}
\begin{pmatrix}
x \\ y
\end{pmatrix}
= \begin{pmatrix}
5 \\ 8
\end{pmatrix}
\Leftrightarrow
\begin{pmatrix}
x \\ y
\end{pmatrix}
= \begin{pmatrix}
1 & 2 \\
2 & 3
\end{pmatrix}^{-1}
\begin{pmatrix}
5 \\ 8
\end{pmatrix}
$$

## 5. 행렬식

### 5.1. 행렬식의 정의

$S_n$을 $\{1,\ldots,n\}$의 순열군이라 하면

$$\det A=\sum_{\sigma\in S_n}\operatorname{sgn}(\sigma)\prod_{i=1}^n a_{i,\sigma(i)}.$$

순열의 부호는 전도수 $N(\sigma)=\#\{(i,j):i<j,\sigma(i)>\sigma(j)\}$를 이용하여 $(-1)^{N(\sigma)}$로 정의한다. 위 공식은 각 열(또는 행)에 대해 선형이고 두 열을 교환하면 부호가 바뀌며 $\det I=1$인 유일한 함수다. 두 열이 같으면 교대성에 의해 행렬식은 0이다. 유일성은 각 열을 표준기저의 선형결합으로 전개하면 반복된 기저벡터를 포함하는 항은 사라지고 순열에 해당하는 항만 남는 것으로 확인된다.

정사각행렬 $A$를 하나의 스칼라 값으로 대응시키는 함수. $\det A = |A|$

- 실수 정사각행렬에서 $|\det A|$는 부피의 배율이고 부호는 방향 보존 여부를 나타낸다
- 행렬식은 행렬의 노름이 아니다. 크기를 측정하는 방법에는 Frobenius 노름 등이 있다.

#### 5.1.1. 기본 성질

* $0 \times 0$: $\det(\varnothing)=1$ (빈 곱의 관례)
* $1 \times 1$: $\det(a) = a$
* $2 \times 2$: 

$$\det\begin{pmatrix} a & b \\ c & d \end{pmatrix} = ad - bc$$

$M_{ij}$는 i행 j열을 제외한 나머지 행렬성분들로 구성된 행렬의 행렬식 (minor determinant, 소행렬식) 
* $3 \times 3$:
   
   $$
   \det\begin{pmatrix}
   a_{11} & a_{12} & a_{13} \\
   a_{21} & a_{22} & a_{23} \\
   a_{31} & a_{32} & a_{33}
   \end{pmatrix}
   = a_{11}M_{11} - a_{12}M_{12} + a_{13}M_{13}
   $$

* $4 \times 4$:
   
   $$\det A = a_{11}M_{11} - a_{12}M_{12} + a_{13}M_{13} - a_{14}M_{14}   $$

행을 기준으로 안하고, $a_{11}, a_{21}, a_{31}$같은 열을 기준으로 전개해도 무방.

### 5.2. 역행렬 (Inverse Matrix)

행렬식이 0이 아닌 정사각행렬 $A$의 역행렬은

$$

A^{-1} = \frac{1}{\det A}
\begin{pmatrix}
C_{11} & C_{21} & \cdots \\
C_{12} & C_{22} & \cdots \\
\vdots & \vdots & \ddots
\end{pmatrix}
$$

단, $C_{ij} = (-1)^{i+j}M_{ij}$ (여인수, cofactor)  
$M_{ij}$ : 소행렬식(minor)  

예:

$$
\begin{pmatrix}
a & b \\ c & d
\end{pmatrix}^{-1}
= \frac{1}{ad-bc}
\begin{pmatrix}
d & -b \\ -c & a
\end{pmatrix}
$$

같은 크기의 정사각행렬에서 $AB=I$이면 $A$가 전사이므로 가역이고 $B=A^{-1}$이다. 따라서 $BA=I$이다. 직사각행렬에서는 일반적으로 성립하지 않는다.  

### 5.3. 크래머 공식 (Cramer's Rule)

연립일차방정식 $AX = B$에서, $A$가 행렬식이 0이 아닌 정사각행렬일 때
각 변수 $x_j$는 다음으로 구할 수 있다.

$$x_j = \frac{\det A_j}{\det A}$$

단, $A_j$는 $A$의 $j$번째 열을 $B$의 열로 바꾼 행렬이다.

### 5.4. 행렬식의 기본성질들

#### 5.4.1. 전치행렬의 행렬식

$$\det(A^T) = \det(A)$$

#### 5.4.2. 역행렬의 행렬식

$A$의 역행렬 $A^{-1}$이 존재하면:

$$\det(A^{-1}) = \frac{1}{\det(A)}$$

#### 5.4.3. 여인수 (Cofactor)

$C_{ij} = (-1)^{i+j}M_{ij}$로 정의되며, $i$번째 행과 $j$번째 열을 제거한 소행렬식에 부호를 붙인 값이다.

#### 5.4.4. 행 연산과 행렬식

한 행(열)에 다른 행(열)의 배수를 더해도 행렬식 값은 변하지 않는다.

#### 5.4.5. 곱의 행렬식

$$\det(AB) = \det(A)\det(B)$$

**따름정리**

* 직교행렬 $A$에서 $\det(A) = \pm 1$ 
    (∵ $AA^T = I$로부터 $\det(AA^T) = \det(A)\det(A^T) = \det(I) = 1$)
* 멱등행렬 $A$에서 $\det(A) = 0$ 또는 $1$ 
    (∵ $A^2 = A$로부터 $\det(A^2) = \det(A)$, 즉 $(\det A)^2 = \det A$)

#### 5.4.6. 여인수 전개

행렬식을 특정 행이나 열을 기준으로 여인수를 이용하여 전개하는 방법

$$\det A = \sum_{j=1}^{n} a_{ij}C_{ij} = \sum_{i=1}^{n} a_{ij}C_{ij}$$

**여인수를 이용한 역행렬 공식**  
$\det(A) \neq 0$일 때, 역행렬의 $(i,j)$ 성분은:

$$(A^{-1})_{ij} = \frac{(-1)^{i+j}M_{ji}}{\det(A)}$$

즉, $j$행 $i$열을 제거한 소행렬식에 부호를 붙이고 $\det(A)$로 나눈 값이다.  
**행렬 형태**:

$$A^{-1} = \frac{1}{\det(A)}\begin{pmatrix}
C_{11} & C_{21} & \cdots & C_{n1} \\
C_{12} & C_{22} & \cdots & C_{n2} \\
\vdots & \vdots & \ddots & \vdots \\
C_{1n} & C_{2n} & \cdots & C_{nn}
\end{pmatrix}$$

여기서 $C_{ij} = (-1)^{i+j}M_{ij}$는 여인수(cofactor)이며, **여인수행렬의 전치**를 $\det(A)$로 나눈다.

#### 5.4.7. 라플라스 전개 (Laplace Expansion)

하나 이상의 행을 이용한 여인수 전개다. 행 인덱스 집합 $I$의 크기가 $k$일 때

$$\det A=\sum_{J:\,|J|=k}(-1)^{\sum I+\sum J}\det A[I,J]\det A[I^c,J^c].$$

각 집합의 인덱스는 오름차순으로 배열한다. $k=1$이면 보통의 여인수 전개다.

#### 5.4.8. 행렬식의 합과 차

일반적으로 $\det(A + B) \neq \det(A) + \det(B)$이다.
단, 특정 행만 다른 경우:

$$\det\begin{pmatrix} a_1 + b_1 \\ a_2 \\ \vdots \end{pmatrix} = \det\begin{pmatrix} a_1 \\ a_2 \\ \vdots \end{pmatrix} + \det\begin{pmatrix} b_1 \\ a_2 \\ \vdots \end{pmatrix}$$

**정리 (곱의 행렬식).** $\det(AB)=\det A\det B$.

**증명.** $B=[b_1,\ldots,b_n]$이라 두고 $g(b_1,\ldots,b_n)=\det[Ab_1,\ldots,Ab_n]$을 정의한다. $g$는 교대 다중선형이며 $g(e_1,\ldots,e_n)=\det A$이다. 유일성 논리와 같은 전개로

$$
\begin{aligned}
g(b_1,\ldots,b_n)
&=\sum_{i_1,\ldots,i_n}\left(\prod_{j=1}^n b_{i_jj}\right)g(e_{i_1},\ldots,e_{i_n})\\
&=\det A\sum_{\sigma\in S_n}\operatorname{sgn}(\sigma)\prod_{j=1}^n b_{\sigma(j),j}
=\det A\det B.
\end{aligned}
$$

따라서 $\det(AB)=\det A\det B$이다. 특이행렬에도 성립한다. $\square$

**따름정리.** $\det(A^k)=(\det A)^k$, $\det(cA)=c^n\det A$, $\det(A^{-1})=1/\det A$이다. 실수 직교행렬 $Q$는 $\det(Q)^2=\det(Q^TQ)=1$이다. 정사각행렬의 SVD $A=U\Sigma V^T$에서 $|\det A|=\prod_{i=1}^n\sigma_i$이며 영인 특이값도 포함한다.

**수반행렬 공식의 증명.** $\operatorname{adj}A=(C_{ji})$라 두면

$$
(A\operatorname{adj}A)_{ij}=\sum_k a_{ik}C_{jk}
=\begin{cases}\det A&i=j,\\0&i\ne j.\end{cases}
$$

두 번째 경우에는 $j$행을 $i$행으로 교체한 행렬의 여인수 전개가 되므로 두 행이 같아 행렬식이 0이다. 마찬가지로 $\operatorname{adj}A\,A=(\det A)I$이다. $\det A\ne0$이면 양변을 나누어 역행렬 공식을 얻는다.

**크래머 공식의 증명.** $b=\sum_i x_i a_i$를 $j$번째 열에 넣고 다중선형성을 적용하면 $i\ne j$인 항은 같은 열이 두 개이므로 0이다. 따라서 $\det A_j=x_j\det A$이다.

**행 연산:** 행 교환은 부호 반전, $c$배는 행렬식도 $c$배, 다른 행의 배수를 더하면 불변이다. 삼각행렬에서는 순열 전개에서 항등순열만 남아 대각원소의 곱이 된다.

### 5.5. 반데르몬드 행렬식 (Vandermonde Determinant)

**정의**  
서로 다른 수 $x_1, x_2, \ldots, x_n$에 대한 반데르몬드 행렬(Vandermonde matrix) 에서,  
반데르몬드 행렬식 (Vandermonde Determinant)은

$$
\begin{gathered}
V = \begin{pmatrix}
1 & x_1 & x_1^2 & \cdots & x_1^{n-1} \\
1 & x_2 & x_2^2 & \cdots & x_2^{n-1} \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
1 & x_n & x_n^2 & \cdots & x_n^{n-1}
\end{pmatrix} \\
\det(V) = \prod_{1 \leq i < j \leq n} (x_j - x_i)
\end{gathered}
$$

**증명.** $x_n$에 관한 다항식으로 보면 차수는 최대 $n-1$이고 $x_n=x_i$ ($i<n$)일 때 두 행이 같아 0이다. 최고차항의 계수는 마지막 행과 열의 여인수인 $\det V_{n-1}$이다. 따라서

$$\det V_n=\det V_{n-1}\prod_{i=1}^{n-1}(x_n-x_i)=\prod_{1\le i<j\le n}(x_j-x_i).\quad\square$$

**성질 및 응용**

* $x_i = x_j$ ($i \neq j$)이면 $\det(V) = 0$ (행렬식 공식과 일치)
* **다항식 보간**: 반데르몬드 행렬은 라그랑주 보간(Lagrange interpolation)에서 핵심
* **선형독립성**: $x_1, \ldots, x_n$이 모두 다르면 $V$는 정칙 (계수 연립방정식의 유일해 존재)
* **수치해석**: 라그랑주 다항식의 계수 계산에 사용되지만, 수치 안정성이 낮음

## 6. 정칙행렬과 역행렬

역행렬이 존재하는 정사각행렬

### 6.1. 정칙행렬의 조건

정사각행렬 $A$가 정칙행렬이 되기 위한 필요충분조건:

계수–영차원 정리에 의해 $r(A)=n\iff\ker A=\{0\}$이며, 이는 전사 및 단사와 동치다. $r(A)=n$이면 행 소거로 $EA=I$가 되는 가역행렬 $E$가 존재하므로 $A^{-1}=E$이다. 가역이면 $1=\det A\det A^{-1}$이므로 $\det A\ne0$이고, 역은 수반행렬 공식에서 따른다.

$$ \begin{aligned} &A\text{가 가역이다}\\ \Longleftrightarrow\;&A^{-1}\text{가 존재한다}\\ \Longleftrightarrow\;&A\text{가 nonsingular이다}\\ \Longleftrightarrow\;&\det(A)\neq 0\\ \Longleftrightarrow\;&\text{rank}(A)=n\\ \Longleftrightarrow\;&\ker(A)=\{\mathbf 0\}\\ \Longleftrightarrow\;&A\mathbf x=\mathbf 0\text{의 해가 }\mathbf x=\mathbf 0\text{뿐이다}\\ \Longleftrightarrow\;&A\text{의 열벡터들이 선형독립이다}\\ \Longleftrightarrow\;&A\text{의 행벡터들이 선형독립이다}\\ \Longleftrightarrow\;&0\text{이 }A\text{의 고윳값이 아니다}\\ \Longleftrightarrow\;&A\mathbf x=\mathbf b\text{가 모든 }\mathbf b\text{에 대해 유일해를 가진다}\\ \Longleftrightarrow\;&\mathbf x\mapsto A\mathbf x\text{가 일대일대응이다}. \end{aligned} $$

### 6.2. 정칙행렬의 성질

* $A$가 정칙행렬이면 $A^{-1}$도 정칙행렬이다
* $A$, $B$가 정칙행렬이면 $AB$도 정칙행렬이며, $(AB)^{-1} = B^{-1}A^{-1}$
* $A$가 정칙행렬이면 $\det(A^{-1}) = \frac{1}{\det(A)}$
* $A$가 정칙행렬이면 $A^T$도 정칙행렬이며, $(A^T)^{-1} = (A^{-1})^T$

### 6.3. 특이행렬 (Singular Matrix)

역행렬이 존재하지 않는 정사각행렬 (즉, $\det(A) = 0$인 행렬)

영어의 singular에는 단순히 문법의 '단수'뿐 아니라 "보통의 규칙에서 벗어난 특별한 상태, 예외적인 상태, 정상적으로 작동하지 않는 지점" 의 뜻이 있다.  
수학에서 singularity는 함수나 기하학적 대상이 정상적인 성질을 잃는 지점을 가리킨다. 예를 들어 $1/x$는 $x=0$에서 정의되지 않으므로 $x=0$이 특이점이다. 곡선의 접선이 정상적으로 정의되지 않는 점도 singular point라고 한다. 

행렬에서도 같은 관점이 적용된다. 가역 선형변환은 공간의 차원을 보존하지만, singular matrix가 나타내는 선형변환은 어떤 방향을 완전히 눌러서 차원을 낮춘다.

### 6.4. 역행렬

### 6.5. 역행렬의 성질

* $(AB)^{-1} = B^{-1}A^{-1}$
* $(A^T)^{-1} = (A^{-1})^T$
* $A$가 정칙이면 $\det(A^{-1}) = \frac{1}{\det(A)}$
* $(A^{-1})^{-1} = A$
* $(A \otimes B)^{-1} = A^{-1} \otimes B^{-1}$
* $(A \oplus B)^{-1} = A^{-1} \oplus B^{-1}$

#### 6.5.1. 예제

$A, B, A+B$가 모두 정칙행렬이면

$$ (A^{-1}+B^{-1})^{-1} = A(A+B)^{-1}B= B(A+B)^{-1}A$$

이다.

유한 등비합은 $(X-I)\sum_{j=0}^{n-1}X^j=X^n-I$이므로 $X-I$가 가역이면 $\sum_{j=0}^{n-1}X^j=(X-I)^{-1}(X^n-I)$이다.

## 7. 블록행렬과 행렬 연산

### 7.1. 분할행렬 (Partitioned Matrix)

행렬을 여러 개의 부분행렬(submatrix)로 나누어 표현한 것

#### 7.1.1. 분할행렬의 전치

분할행렬 $A = \begin{pmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{pmatrix}$에 대해

$$A^T = \begin{pmatrix} A_{11}^T & A_{21}^T \\ A_{12}^T & 
A_{22}^T \end{pmatrix}$$

#### 7.1.2. 분할행렬의 덧셈

분할행렬 $A = \begin{pmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{pmatrix}$, $B = \begin{pmatrix} B_{11} & B_{12} \\ B_{21} & B_{22} \end{pmatrix}$에 대해

$$A + B = \begin{pmatrix} A_{11}+B_{11} & A_{12}+B_{12} \\ 
A_{21}+B_{21} & A_{22}+B_{22} \end{pmatrix}$$
단, 각 블록의 차원이 일치해야 한다.

#### 7.1.3. 분할행렬의 곱셈

$A = \begin{pmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{pmatrix}$, $B = \begin{pmatrix} B_{11} & B_{12} \\ B_{21} & B_{22} \end{pmatrix}$일 때

$$AB = \begin{pmatrix} A_{11}B_{11} + A_{12}B_{21} & A_{11}B_{12} + A_{12}B_{22} \\ A_{21}B_{11} + A_{22}B_{21} & A_{21}B_{12} + A_{22}B_{22} \end{pmatrix}$$

단, 인접한 블록의 차원이 곱셈 조건을 만족해야 한다.

#### 7.1.4. 분할행렬의 행렬식

$A = \begin{pmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{pmatrix}$이고 $A_{ij}$의 크기가 $n_i \times n_j$인 행렬 (대각블록만 정사각형)일 때:

* $A_{11}$이 정칙이면: 

$$\det(A) = \det(A_{11})\det(A_{22} - A_{21}A_{11}^{-1}A_{12})$$

* $A_{22}$가 정칙이면: 

$$\det(A) = \det(A_{22})\det(A_{11} - A_{12}A_{22}^{-1}A_{21})$$

* $A_{12} = 0$ (또는 $A_{21} = 0$)인 블록 삼각행렬: 

$$\det(A) = \det(A_{11})\det(A_{22})$$

**참고**: 우변의 $A_{22} - A_{21}A_{11}^{-1}A_{12}$ 또는 $A_{11} - A_{12}A_{22}^{-1}A_{21}$를 **슈어 보수행렬(Schur complement)** 이라 한다.

**증명** ($A_{11}$이 정칙인 경우):  
다음 행렬 변환을 고려한다:

$$\begin{pmatrix} I & 0 \\ -A_{21}A_{11}^{-1} & I \end{pmatrix}\begin{pmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{pmatrix} = \begin{pmatrix} A_{11} & A_{12} \\ 
0 & A_{22} - A_{21}A_{11}^{-1}A_{12} \end{pmatrix}$$

양변에 행렬식을 취하면:

$$\det\begin{pmatrix} I & 0 \\ -A_{21}A_{11}^{-1} & I \end{pmatrix} \cdot \det(A) = \det\begin{pmatrix} A_{11} & A_{12} \\ 0 & A_{22} - A_{21}A_{11}^{-1}A_{12} \end{pmatrix}
$$

좌측 블록 삼각행렬의 행렬식은 대각블록의 곱이므로:

$$\det\begin{pmatrix} I & 0 \\ -A_{21}A_{11}^{-1} & I \end{pmatrix} = \det(I) \cdot \det(I) = 1$$

우측 블록 삼각행렬의 행렬식도:

$$\det\begin{pmatrix} A_{11} & A_{12} \\ 0 & A_{22} - A_{21}A_{11}^{-1}A_{12} \end{pmatrix} = \det(A_{11})\det(A_{22} - A_{21}A_{11}^{-1}A_{12})$$

따라서:

$$\det(A) = \det(A_{11})\det(A_{22} - A_{21}A_{11}^{-1}A_{12})$$

#### 7.1.5. 분할행렬의 역행렬

$A = \begin{pmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{pmatrix}$이고 $A_{ij}$의 크기가 $n_i \times n_j$인 행렬 (대각블록만 정사각형)일 때, 역행렬은 다음과 같이 구할 수 있다.

**$A_{11}$과 $S$가 정칙인 경우 ($S = A_{22} - A_{21}A_{11}^{-1}A_{12}$)**

$$

A^{-1} = \begin{pmatrix} A_{11}^{-1} + A_{11}^{-1}A_{12}S^{-1}A_{21}A_{11}^{-1} & -A_{11}^{-1}A_{12}S^{-1} \\ -S^{-1}A_{21}A_{11}^{-1} & S^{-1} \end{pmatrix}$$

**$A_{22}$와 $G=A_{11}-A_{12}A_{22}^{-1}A_{21}$가 정칙인 경우.**

$$A^{-1}=\begin{pmatrix} G^{-1} & - G^{-1}A_{12}A_{22}^{-1} \\ -A_{22}^{-1}A_{21}G^{-1} & A_{22}^{-1} + A_{22}^{-1}A_{21}G^{-1}A_{12}A_{22}^{-1} \end{pmatrix} 
$$

**증명**:

$$\begin{pmatrix} I & 0 \\ -A_{21}A_{11}^{-1} & I \end{pmatrix}\begin{pmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{pmatrix}\begin{pmatrix} I & -A_{11}^{-1}A_{12} \\ 0 & I \end{pmatrix} = \begin{pmatrix} A_{11} & 0 \\ 0 & 
S \end{pmatrix}$$

따라서,

$$\begin{pmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{pmatrix}^{-1} = \begin{pmatrix} I & -A_{11}^{-1}A_{12} \\ 0 & I \end{pmatrix}\begin{pmatrix} A_{11}^{-1} & 0 \\ 0 & S^{-1} \end{pmatrix}\begin{pmatrix} I & 0 \\ A_{21}A_{11}^{-1} & I \end{pmatrix}$$

### 7.2. 특수한 행렬의 역행렬과 행렬식

#### 7.2.1. 행렬 섭동 공식 (Matrix Perturbation Formulas)

**행렬식 보조정리 (Determinant Lemma)**

$m \times 1$ 열벡터 $a$, $b$에 대해:

$$\det(I + ab^T) = 1 + b^Ta$$

**증명.** 블록행렬 $\begin{pmatrix}I&a\\-b^T&1\end{pmatrix}$에 두 슈어 보수 공식을 적용하면 $\det(I+ab^T)=1+b^Ta$이다. 일반화하면 $\det(A+UV^T)=\det A\det(I_k+V^TA^{-1}U)$이다.

**셔먼-모리슨 공식 (Sherman-Morrison Formula)**

$m \times 1$ 열벡터 $a$, $b$에 대해 $1 + b^Ta \neq 0$이면:

$$(I + ab^T)^{-1} = I - \frac{ab^T}{1 + b^Ta}$$

**증명.** $(ab^T)^2=(b^Ta)ab^T$를 적용하면

$$ (I+ab^T)\left(I-\frac{ab^T}{1+b^Ta}\right)=I+ab^T-\frac{(1+b^Ta)ab^T}{1+b^Ta}=I.$$

**일반화: 우드버리 행렬 항등식 (Woodbury Matrix Identity)**

$A\in F^{m\times m}$가 가역이고 $U,V\in F^{m\times k}$이며 $I_k+V^TA^{-1}U$가 가역일 때:

$$(A + UV^T)^{-1} = A^{-1} - A^{-1}U(I_k + V^TA^{-1}U)^{-1}
V^TA^{-1}$$

**증명.** $K=I_k+V^TA^{-1}U$라 하면 우변을 $R$로 두었을 때

$$ (A+UV^T)R=I+UV^TA^{-1}-UKK^{-1}V^TA^{-1}=I.$$

### 7.3. 대각합 (Trace)

정사각행렬의 대각성분의 합

$$\text{tr}(A) = \sum_{i=1}^{n} a_{ii}$$

#### 7.3.1. 대각합의 성질

* $\text{tr}(A^T) = \text{tr}(A)$
* $\text{tr}(A + B) = \text{tr}(A) + \text{tr}(B)$
* $\text{tr}(AB) = \text{tr}(BA)$
* $\text{tr}(ABC) = \text{tr}(BCA) = \text{tr}(CAB)$ (순환 성질)  
    **증명**:  
    임의의 $n \times n$ 행렬 $A, B, C$에 대해,
    
    $$\text{tr}(ABC) = \sum_{i=1}^n (ABC)_{ii}$$

    행렬곱의 성분은
    
    $$(ABC)_{ii} = \sum_{j=1}^n \sum_{k=1}^n a_{ij}b_{jk}c_{ki}$$

    따라서,
    
    $$\text{tr}(ABC) = \sum_{i=1}^n \sum_{j=1}^n \sum_{k=1}^n a_{ij}b_{jk}c_{ki}$$

    지수 $i, j, k$를 순환적으로 바꾸면,
    
    $$\sum_{i,j,k} a_{ij}b_{jk}c_{ki} = \sum_{j,k,i} b_{jk}c_{ki}a_{ij} = \sum_{k,i,j} c_{ki}a_{ij}b_{jk}$$

    즉,
    
    $$\text{tr}(ABC) = \text{tr}(BCA) = \text{tr}(CAB)$$
    
### 7.4. 스칼라의 대각합 표현

임의의 벡터 $x \in \mathbb{R}^n$과 행렬 $A \in \mathbb{R}^{n \times n}$에 대해 다음이 성립한다:

$$x^TAx = \text{tr}(Axx^T)$$

**설명**: $x^TAx$는 스칼라이고, 스칼라는 $1 \times 1$ 행렬이므로 자기 자신의 대각합과 같다. 여기에 대각합의 순환 성질을 적용하면 우변으로 변환할 수 있다.

**증명**:

**1단계: 좌변 전개**

$$x^TAx = \sum_{i=1}^{n} \sum_{j=1}^{n} x_i a_{ij} x_j$$

**2단계: 우변 전개 - 행렬 $Axx^T$의 $(i,i)$ 성분 계산**

먼저 행렬 $Axx^T$의 $(i,i)$ 성분을 계산한다:

$$(Axx^T)_{ii} = \sum_{j=1}^{n} a_{ij}(xx^T)_{ji}$$

여기서 $(xx^T)_{ji} = x_j x_i$이므로:

$$(Axx^T)_{ii} = \sum_{j=1}^{n} a_{ij} x_j x_i$$

**3단계: 대각합(trace) 계산**

$$\text{tr}(Axx^T) = \sum_{i=1}^{n} (Axx^T)_{ii} = \sum_{i=1}^{n} \sum_{j=1}^{n} a_{ij} x_j x_i$$

**4단계: 좌변과 우변이 같음을 확인**

$$\sum_{i=1}^{n} \sum_{j=1}^{n} a_{ij} x_j x_i = \sum_{i=1}^{n} \sum_{j=1}^{n} x_i a_{ij} x_j = x^TAx$$

(곱셈의 교환법칙 적용: $x_i a_{ij} x_j = a_{ij} x_j x_i$)

따라서:

$$x^TAx = \text{tr}(Axx^T)$$

#### 7.4.1. 기댓값과 정사영행렬의 상호작용

정사영행렬 $\Pi$와 확률벡터 $\mathbf{e}$에 대해:

$$E[\mathbf{e}^\top (I - \Pi) \mathbf{e}] = \text{trace}[(I - \Pi) E[\mathbf{e} \mathbf{e}^\top]]$$

**증명**:

$$E[\mathbf{e}^\top (I - \Pi) \mathbf{e}] = E[\text{trace}[\mathbf{e}^\top (I - \Pi) \mathbf{e}]]$$

대각합의 순환 성질을 이용하면:

$$= E[\text{trace}[(I - \Pi) \mathbf{e} \mathbf{e}
^\top]]$$

기댓값과 대각합 연산의 순서를 바꾸면:

$$= \text{trace}[E[(I - \Pi) \mathbf{e} \mathbf{e}
^\top]]$$

$(I - \Pi)$는 상수행렬이므로:

$$= \text{trace}[(I - \Pi) E[\mathbf{e} \mathbf{e}
^\top]]$$

**경우 1**: $E[\mathbf{e}] = 0$이면 (중심화된 오차)

$$\text{Cov}(\mathbf{e}) = E[\mathbf{e} \mathbf{e}
^\top]$$

따라서:

$$E[\mathbf{e}^\top (I - \Pi) \mathbf{e}] = \text{trace}[(I - \Pi) \text{Cov}(\mathbf{e})]$$

**경우 2**: 평균이 0이고 $\text{Cov}(\mathbf{e}) = \sigma^2 I$ (등분산·무상관 오차)이면:

$$E[\mathbf{e}^\top (I - \Pi) \mathbf{e}] = \sigma^2 \text{trace}(I - \Pi) = \sigma^2 [n - \text{rank}(\Pi)]$$

**응용 (회귀분석에서)**:
고정 설계 $X$, $Y=X\beta+e$, $E[e]=0$, $\operatorname{Cov}(e)=\sigma^2 I$, $n>p$인 최소제곱회귀에서 잔차제곱합의 기댓값:

$$E[\text{RSS}] = E[\mathbf{e}^\top (I - \Pi_X) \mathbf{e}] = \text{trace}[(I - \Pi_X) \sigma^2 I] = 
\sigma^2(n - p)$$

여기서 $\Pi_X = X(X^TX)^{-1}X^T$는 $X$의 열공간으로의 정사영행렬이고, $p = \text{rank}(X)$는 열 최대계수인 설계행렬의 열 개수이다. 왜 이 식인지는 '열벡터공간으로의 정사영행렬' 참고

따라서 불편추정량:

$$\hat{\sigma}^2 = \frac{\text{RSS}}{n-p}$$

### 7.5. 전치

$$(A + B)^T = A^T + B^T$$

$$(ABC)^T = C^T B^T A^T$$

**증명.** $(AB)^T_{ij}=(AB)_{ji}=\sum_k a_{jk}b_{ki}=\sum_k (B^T)_{ik}(A^T)_{kj}=(B^TA^T)_{ij}$이다.

일반적으로 $(A_1 A_2 \cdots A_n)^T = A_n^T \cdots A_2^T A_1^T$

#### 7.5.1. 랭크-1 행렬 $ab^T$의 제곱

$a,b \in \mathbb{R}^{m}$ (열벡터)라 두면 $ab^T$는 $m\times m$ 행렬이고,

$$
(ab^T)(ab^T)=a(b^Ta)b^T=(b^Ta)\,ab^T
$$

여기서 $b^Ta$는 $1\times1$ 스칼라이므로 행렬곱에서 자유롭게 앞으로 뺄 수 있다. 

### 7.6. 분할행렬의 곱셈

$A = \begin{pmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{pmatrix}$, $B = \begin{pmatrix} B_{11} \\ B_{21} \end{pmatrix}$일 때

$$AB = \begin{pmatrix} A_{11}B_{11} + A_{12}B_{21} \\ A_{21}B_{11} + A_{22}B_{21} \end{pmatrix}$$

순서 주의! ($A_{11}B_{11}$ 이지 $B_{11}A_{11}$ 순서가 아니다)

분할이 적절하게 이루어진 경우, 일반 행렬곱과 동일한 방식으로 계산 가능

### 7.7. 하다마드 곱 (Hadamard Product)

같은 크기의 행렬 $A$, $B$에 대해 성분별 곱

$$A \circ B = (a_{ij} \cdot b_{ij})$$

### 7.8. 행렬의 직합 (Direct Sum)

블록 대각행렬 형태로 행렬을 결합

$$A \oplus B = \begin{pmatrix} A & 0 \\ 0 & B \end{pmatrix}$$

#### 7.8.1. 행렬 직합의 일반화

$$
\begin{gathered}
A \oplus B \oplus C = \begin{pmatrix} A & 0 & 0 \\ 0 & B & 0 \\ 0 & 0 & C \end{pmatrix} \\
\bigoplus_{l=1}^{k} A_l = \text{diag}\{A_1, A_2, \ldots, 
A_k\}
\end{gathered}
$$

#### 7.8.2. 행렬 직합의 성질

* $(A \oplus B) + (C \oplus D) = (A+C) \oplus (B+D)$
* $(A \oplus B)(C \oplus D) = (AC) \oplus (BD)$

맞다. 블록 대각행렬을 만드는 것도 direct sum의 한 종류지만, 직합의 본질은 "벡터가 여러 부분공간의 성분으로 유일하게 분해된다"는 것이다.

**해석.** $A\oplus B$는 외부 직합 위에서 $(x,y)\mapsto(Ax,By)$를 나타낸다. 따라서 $r(A\oplus B)=r(A)+r(B)$이며 정사각 블록의 경우 $\det(A\oplus B)=\det A\det B$이다. 부분공간의 직합과 불변부분공간은 앞 절에서 이미 정의하였다.

### 7.9. 크로네커 곱 (Kronecker product)

행렬의 텐서곱에 해당하는 성분 배열이며, 벡터공간의 데카르트 곱과 구별한다.

$A = (a_{ij})_{p \times q}$, $B$가 $m \times n$ 행렬일 때

$$A \otimes B = \begin{pmatrix} 
a_{11}B & a_{12}B & \cdots & a_{1q}B \\
a_{21}B & a_{22}B & \cdots & a_{2q}B \\
\vdots & \vdots & \ddots & \vdots \\
a_{p1}B & a_{p2}B & \cdots & a_{pq}B\end{pmatrix}$$

#### 7.9.1. 직적의 성질

* **전치**: $(A \otimes B)^T = A^T \otimes B^T$
* **벡터의 직적**: $x^T \otimes y = yx^T$ (외적)
* **스칼라 곱**: $\lambda \otimes A = \lambda A = A \otimes \lambda$
* **곱셈**: $(A \otimes B)(X \otimes Y) = AX \otimes BY$ (단, 곱이 정의될 때)
* **대각행렬**: $D_k = \text{diag}\{d_1, d_2, \ldots, d_k\}$일 때
    
$$D_k \otimes A = d_1A \oplus d_2A \oplus \cdots 
\oplus d_kA$$

* **대각합**: $\operatorname{tr}(A\otimes B)=\operatorname{tr}(A)\operatorname{tr}(B)$이다(정사각 블록).

**증명.** $\sum_{i,j}a_{ii}b_{jj}=(\sum_i a_{ii})(\sum_j b_{jj})$이다.
* **행렬식**: $A$가 $p \times p$, $B$가 $m \times m$ 정방행렬일 때
    
$$\det(A \otimes B) = \det(A)^m \cdot \det(B)^p$$

⚠️ 분할행렬에 대해 $[A_1\ A_2] \otimes B = [A_1 \otimes B\ A_2 \otimes B]$는 성립하지만, $A\otimes[B_1\ B_2]=[A\otimes B_1\ A\otimes B_2]$는 일반적으로 성립하지 않으며 열 순서의 치환이 필요하다.

**크로네커 곱의 곱셈 증명.** 블록 $(i,j)$는 $\sum_k a_{ik}B x_{kj}Y=(AX)_{ij}BY$이다. 따라서 $(A\otimes B)(X\otimes Y)=AX\otimes BY$이다.

**행렬식의 증명.** $A\otimes B=(A\otimes I_m)(I_p\otimes B)$이다. $I_p\otimes B$는 $B$를 $p$개 갖는 블록 대각행렬이며, $A\otimes I_m$은 좌표를 치환하면 $I_m\otimes A$와 닮음이다. 따라서

$$\det(A\otimes B)=\det(A)^m\det(B)^p.$$

## 8. 내적과 노름

### 8.1. 내적공간 (Inner product space)

내적은 $\langle\cdot,\cdot\rangle:V\times V\to F$이며 두 번째 인수에 대한 선형성, 켤레대칭성 $\langle u,v\rangle=\overline{\langle v,u\rangle}$, 양정치성 $\langle v,v\rangle\ge0$ 및 등호와 $v=0$의 동치를 만족한다. 따라서 첫 번째 인수에는 켤레선형이다. $F^n$에서는 $\langle u,v\rangle=u^*v$이다.

**코시–슈바르츠 부등식.** $|\langle u,v\rangle|\le\|u\|\|v\|$, $\|v\|=\sqrt{\langle v,v\rangle}$이다. $u\ne0$이면 $c=\langle u,v\rangle/\|u\|^2$로 두어

$$0\le\|v-cu\|^2=\|v\|^2-\frac{|\langle u,v\rangle|^2}{\|u\|^2}.$$

등호는 두 벡터가 선형종속인 경우에 성립한다. 삼각부등식도

$$\|u+v\|^2=\|u\|^2+2\operatorname{Re}\langle u,v\rangle+\|v\|^2\le(\|u\|+\|v\|)^2$$

에서 따른다.

**정의.** 노름은 양의 정부호성, 절대동차성 $\|cv\|=|c|\|v\|$, 삼각부등식을 만족하는 실수값 함수다. 모든 내적은 노름을 유도하지만 모든 노름이 내적에서 유도되는 것은 아니다. 예를 들어 $\ell_1$ 노름은 평행사변형 항등식을 일반적으로 만족하지 않는다.

**직교직합.** 서로 직교하는 부분공간의 합은 직합이다. $\sum_i v_i=0$이면 $0=\|\sum_i v_i\|^2=\sum_i\|v_i\|^2$이므로 전부 0이다.

## 9. 벡터 및 행렬 노름

### 9.1. 유클리드 노름 (Euclidean Norm)

벡터 $x \in \mathbb{R}^n$에 대해:

$$\|x\|_2 = \sqrt{x^Tx} = \sqrt{\sum_{i=1}^{n} x_i^2}$$

**성질**:

* $\|x\|_2 \geq 0$이고, $\|x\|_2 = 0 \Leftrightarrow x = 0$
* $\|cx\|_2 = |c| \|x\|_2$ (양의 동차성)
* $\|x + y\|_2 \leq \|x\|_2 + \|y\|_2$ (삼각부등식)
* $|x^Ty| \leq \|x\|_2 \|y\|_2$ (코시-슈바르츠 부등식)

### 9.2. 프로베니우스 노름 (Frobenius Norm)

행렬 $A = (a_{ij})_{m \times n}$에 대해:

$$\|A\|_F = \sqrt{\sum_{i=1}^{m}\sum_{j=1}^{n} a_{ij}^2} = 
\sqrt{\text{tr}(A^TA)}$$

**성질**:

* $\|A\|_F = \|A^T\|_F$
* $\|AB\|_F \leq \|A\|_F \|B\|_F$
* $\|A + B\|_F \leq \|A\|_F + \|B\|_F$

### 9.3. 스펙트럴 노름 (Spectral Norm)

행렬 $A$의 최대 특이값으로 정의:

$$\|A\|_2 = \max_{\|x\|_2=1} \|Ax\|_2 = \sqrt{\lambda_{\max}(A^TA)}$$

**성질**:

* $\|A\|_2 = \|A^T\|_2$
* $\|AB\|_2 \leq \|A\|_2 \|B\|_2$
* $\|A\|_2 \leq \|A\|_F \leq \sqrt{\text{rank}(A)} \|A\|_2$
* 직교행렬 $Q$에 대해 $\|QA\|_2 = \|AQ\|_2 = \|A\|_2$

## 10. 특수한 행렬과 정사영

### 10.1. 대칭행렬 (Symmetric Matrix)

전치행렬이 자기 자신과 같은 정사각행렬 $A^T = A$

#### 10.1.1. 대칭행렬들의 곱

$(AB)^T = B^TA^T$
* 두 대칭행렬 $A$, $B$의 곱 $AB$가 대칭행렬이 되려면 $AB = BA$이어야 한다
* $A$가 대칭행렬이면 $A^n$도 대칭행렬이다

#### 10.1.2. $AA^T$와 $A^TA$의 성질

임의의 행렬 $A$에 대해:
* $AA^T$와 $A^TA$는 항상 대칭행렬이다
* $AA^T$의 $(i,j)$ 성분은 $A$의 $i$번째 행과 $j$번째 행의 내적
* $A^TA$의 $(i,j)$ 성분은 $A$의 $i$번째 열과 $j$번째 열의 내적
* $AA^T = 0$ (영행렬)이면 $A$는 영행렬이다
* $\text{tr}(AA^T) = 0$이면 $A$는 영행렬이다
* $\text{tr}(AA^T) = \sum_{i,j} a_{ij}^2$ (모든 성분의 제곱합)

**응용**:

$$PXX^T = QXX^T \Rightarrow PX = QX$$

**증명.** $D=P-Q$라 두면 $DXX^T=0$이다. 따라서 $(DX)(DX)^T=DXX^TD^T=0$이고 $\|DX\|_F^2=\operatorname{tr}((DX)(DX)^T)=0$이므로 $DX=0$이다. 이 증명은 $X$가 직사각행렬이어도 성립한다.

### 10.2. 반대칭행렬 (왜대칭행렬이라고도 한다) (Skew-symmetric Matrix)

전치행렬이 자기 자신의 음수와 같은 정사각행렬

$$A^T = -A$$

**성질**:

* 왜대칭행렬의 대각성분은 모두 0이다
* 임의의 정사각행렬 $A$는 대칭행렬과 왜대칭행렬의 합으로 표현할 수 있다:
   
$$A = \frac{1}{2}(A + A^T) + \frac{1}{2}(A - A^T)$$

### 10.4. 합벡터 (Summing Vector)

모든 성분이 1인 벡터 $\mathbf{1}_n = (1, 1, \ldots, 1)^T$

* $\mathbf{1}_n^T x = \sum_{i=1}^{n} x_i$ (벡터의 모든 성분의 합)
* $\mathbf{1}_n \mathbf{1}_n^T = \mathbf{J}_n$ (모든 성분이 1인 $n \times n$ 행렬)
* $A\mathbf{1}_n$은 $A$의 각 행의 합을 성분으로 하는 벡터
* $\mathbf{1}_n^T A$는 $A$의 각 열의 합을 성분으로 하는 행벡터

#### 10.4.2. $\mathbf{J}$ 행렬의 성질

$\mathbf{J}_{r \times s} = \mathbf{1}_r \mathbf{1}_s^T$ (모든 성분이 1인 $r \times s$ 행렬)

**정방행렬 $\mathbf{J}_n$의 성질**:

* $\mathbf{J}_n^2 = n\mathbf{J}_n$
* $\mathbf{J}_n^k = n^{k-1}\mathbf{J}_n$ (모든 양의 정수 $k$)
* $\text{rank}(\mathbf{J}_n) = 1$
* $\mathbf{J}_n$은 대칭행렬이다

#### 10.4.3. 평균행렬 (Averaging Matrix)

$$\bar{\mathbf{J}}_n = \frac{1}{n}\mathbf{J}_n$$

**평균행렬 성질**:

* $\bar{\mathbf{J}}_n^2 = \bar{\mathbf{J}}_n$ (멱등행렬)
* $\bar{\mathbf{J}}_n x = \bar{x}\mathbf{1}_n$ (여기서 $\bar{x} = \frac{1}{n}\sum x_i$는 평균)

#### 10.4.4. 중심화행렬 (Centering Matrix)

$$C_n = I_n - \bar{\mathbf{J}}_n = I_n - \frac{1}{n}\mathbf{J}_n$$

**중심화행렬 성질**:

* $C_n = C_n^T$ (대칭행렬)
* $C_n^2 = C_n$ (멱등행렬)
* $C_n\mathbf{1}_n = \mathbf{0}$
* $C_n\mathbf{J}_n = \mathbf{J}_n C_n = \mathbf{0}$
* $C_n x$는 $x$의 각 성분에서 평균을 뺀 벡터 (중심화된 벡터)

**예제**: 벡터 $x$에 대하여
* 평균: $\bar{x} = \frac{1}{n}\mathbf{1}_n^T x$
* 편차의 제곱합: $\sum(x_i - \bar{x})^2 = x^T C_n x$

**예제 2: 편차제곱합의 행렬 표현**

벡터 $W=(W_1,\dots,W_n)^T$, 합벡터 $\mathbf{1}=(1,\dots,1)^T$, 평균 $\bar W=\frac{1}{n}\mathbf{1}^TW$라 하면

$$S_{WW} = \sum_{i=1}^n (W_i-\bar W)^2 = W^TW-\frac{(\mathbf{1}^TW)^2}{\mathbf{1}^T\mathbf{1}}$$

또한 $\mathbf{1}^T\mathbf{1}=n$이므로

$$S_{WW} = W^T \left(I-\mathbf{1}(\mathbf{1}^T\mathbf{1})^{-1}\mathbf{1}^T\right)W = W^T\left(I-\frac{1}{n} \mathbf{1}\mathbf{1}^T\right)W = W^T C_n W$$

즉, 편차제곱합은 중심화행렬 $C_n$에 의한 이차형식으로 정리된다.

#### 10.4.5. 중심화행렬을 이용한 편차제곱합과 공분산의 표현

벡터 $Z = (Z_1, \ldots, Z_n)^T$, $W = (W_1, \ldots, W_n)^T$라 하고,

$$M_1 = I - \frac{1}{n}\mathbf{1}\mathbf{1}^T$$

를 중심화행렬(centering matrix)이라 하면, 다음과 같이 표현할 수 있다:

**편차제곱합**:

$$S_{ZZ} = \sum_{i=1}^{n}(Z_i - \bar{Z})^2 = Z^T M_1 Z$$

$$S_{WW} = \sum_{i=1}^{n}(W_i - \bar{W})^2 = W^T M_1 W$$

**편차곱의 합** (표본공분산은 $S_{ZW}/(n-1)$, $n>1$):

$$S_{ZW} = \sum_{i=1}^{n}(Z_i - \bar{Z})(W_i - \bar{W}) = Z^T M_1 W$$

**해석**:

* 중심화행렬 $M_1$은 벡터의 각 성분에서 평균을 제거하는 역할을 한다
* $M_1 Z$는 $Z$를 중심화한 벡터 $(Z_1 - \bar{Z}, \ldots, Z_n - \bar{Z})^T$를 생성한다
* 편차제곱합과 공분산은 중심화행렬을 이용한 이차형식으로 간결하게 표현된다

**응용: 표본상관계수**

표본상관계수(sample correlation coefficient)는 다음과 같이 표현된다:

$$r_{ZW} = \frac{S_{ZW}}{\sqrt{S_{ZZ} \cdot S_{WW}}} = \frac{Z^T M_1 W}{\sqrt{Z^T M_1 Z \cdot W^T M_1 W}}$$

**응용: 정규화 편차제곱합과 F-통계량**

회귀분석에서 절편을 포함하는 최소제곱회귀($\mathbf1\in\operatorname{Col}(X)$)에서 총제곱합(TSS), 설명제곱합(ESS), 잔차제곱합(RSS)을 분해할 때:

$$Y^T M_1 Y = \hat{Y}^T M_1 \hat{Y} + e^T e$$

여기서 $\hat{Y} = \Pi_X Y$는 예측값, $e = (I - \Pi_X)Y$는 잔차, $\Pi_X$는 정사영행렬이다.

**증명.** $Y=\hat Y+e$, $\mathbf1^Te=0$, $\hat Y^Te=0$이므로 $M_1e=e$이다. 따라서

$$Y^TM_1Y=\hat Y^TM_1\hat Y+2\hat Y^Te+e^Te=\hat Y^TM_1\hat Y+e^Te.$$

**성질**:

* $M_1 \mathbf{1} = \mathbf{0}$ (중심화행렬은 상수벡터를 영벡터로 변환)
* $M_1^2 = M_1$ (멱등성)
* $M_1^T = M_1$ (대칭성)
* $\text{rank}(M_1) = n-1$ (자유도)
* $\text{tr}(M_1) = n - 1$ (대각합 = 계수 = 자유도)

### 10.5. 멱등행렬 (Idempotent Matrix)

자신의 제곱이 자신과 같은 행렬 $K^2 = K$

* 모든 멱등행렬은 정사각행렬이다
* 단위행렬 $I$와 영행렬 $O$는 멱등행렬이다
* $K$가 멱등행렬이면 $I - K$도 멱등행렬이다
* $K$가 멱등행렬이면 임의의 양의 정수 $r$에 대해 $K^r = K$
* $K - I$는 일반적으로 멱등행렬이 아니다
* $K$가 멱등행렬이고 $K \neq I$이면 $K$는 특이행렬이다 (∵ $\det(K^2) = \det(K)$이므로 $(\det K)^2 = \det K$, 즉 $\det K = 0$ 또는 $1$. 만약 $\det K = 1$이면 $K$는 정칙이고 $K^2 = K$로부터 $K = I$)
* $K$의 고윳값은 0 또는 1이다
* $\text{rank}(K) = \text{tr}(K)$
  - 일반적으로 행렬의 계수를 찾는것은 쉽지 않지만, 멱등행렬이면 tr(K)로 쉽게 계산가능.

- **멱등행렬의 곱**: 두 멱등행렬 $K_1$, $K_2$가 곱셈에 대해 교환가능하면 ($K_1K_2 = K_2K_1$), 그 곱 $K_1K_2$도 멱등행렬이다.
  - **증명**: $(K_1K_2)^2 = K_1K_2K_1K_2 = K_1K_1K_2K_2 = K_1K_2$

#### 10.5.2. 멱등행렬의 예

* $I - \bar{\mathbf{J}}_n$ (중심화행렬)
* $A(A^TA)^{-1}A^T$ ($A$가 열 최대계수 행렬일 때)
- 멱영행렬 (Nilpotent matrix): 어떤 양의 정수 $k$에 대해 $A^k=0$인 행렬이다.
- 대합행렬 (Involutory matrix): $A^2=I$인 행렬이다. 유니포텐트 행렬(unipotent matrix)은 $A-I$가 멱영인 행렬로, 다른 개념이다.

### 10.6. 일반화역행렬 (Generalized Inverse)

행렬 $A$에 대해 $AGA = A$를 만족하는 행렬 $G$를 $A$의 일반화역행렬이라 하고 $A^-$로 표기한다.

#### 10.6.1. 성질

* $GA$는 멱등행렬이다 (증명: $(GA)^2 = GAGA = GA$)
* $AG$는 멱등행렬이다
* $A$가 정칙행렬이면 $A^- = A^{-1}$이다
* 일반화역행렬은 일반적으로 유일하지 않다

#### 10.6.2. 무어-펜로즈 역행렬 (Moore-Penrose Inverse)

다음 네 조건을 모두 만족하는 유일한 일반화역행렬 $A^+$:
1. $AA^+A = A$
2. $A^+AA^+ = A^+$
3. $(AA^+)^T = AA^+$
4. $(A^+A)^T = A^+A$

### 10.7. 직교행렬 (Orthogonal Matrix)

$A^TA = AA^T = I$를 만족하는 정사각행렬, 즉 $A^T = A^{-1}$

#### 10.7.1. 직교행렬의 성질

* 직교행렬의 행벡터들은 서로 직교하는 단위벡터이다
* 직교행렬의 열벡터들은 서로 직교하는 단위벡터이다
* $A$, $B$가 직교행렬이면 $AB$도 직교행렬이다

**성질 1: 고윳값의 절댓값**

$$|\lambda| = 1$$

즉, 직교행렬의 모든 고윳값은 단위원 위에 있다.

**고윳값 절댓값의 증명.** $Qv=\lambda v$이면 $\|Qv\|^2=v^*Q^TQv=\|v\|^2=|\lambda|^2\|v\|^2$이므로 $|\lambda|=1$이다.

**성질 2: 대각합 불변성**

$$\text{tr}(P^TAP) = \text{tr}(A)$$

**성질 3: 행렬식 불변성**

$$\det(P^TAP) = \det(A)$$

**성질 4: 행렬식의 부호**

$$\det(P) = \pm 1$$

**성질 5: 거리 보존**

$$\|P\mathbf{x}\|_2 = \|\mathbf{x}\|_2, \quad \|PA\|_F = \|
A\|_F$$

**성질 6: 각도 보존**

$$\cos\theta = \frac{(P\mathbf{x})^T(P\mathbf{y})}{\|P\mathbf{x}\|_2 \|P\mathbf{y}\|_2} = \frac{\mathbf{x}
^T\mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2}$$

#### 10.7.2. 참고: 정규직교 행과 열을 가지는 행렬

**단위벡터** (unit vector)
: norm이 1인 벡터.  
**직교** : 두 벡터가 $x^Ty=0$을 만족할 때 직교한다고 한다. 
두 단위벡터가 직교하면 **정규직교하는 두 벡터** 라 함.  
벡터집합(set of vectors): 같은 차수의 벡터들을 모아놓은 것.  
정규직교집합(orthonormal set): 정규벡터들을 원소로 가지고, 임의의 서로 다른 두 벡터는 직교하는 집합.  

**정규직교 행을 가지는 행렬**  
$P_{r \times c}$의 행벡터들이 정규직교집합을 이룰 때, $P$는 **정규직교 행을 가진다**(has orthonormal rows)고 하며, 이때

$$PP^T = I_r$$

이 성립한다. 그러나 일반적으로 $P^TP \neq I_c$이다.

**정규직교 열을 가지는 행렬**  
$P_{r \times c}$의 열벡터들이 정규직교집합을 이룰 때, $P$는 **정규직교 열을 가진다**(has orthonormal columns)고 하며, 이때

$$P^TP = I_c$$

이 성립한다. 그러나 일반적으로 $PP^T \neq I_r$이다.

**직교행렬로의 확장**  
만약 $r = c$ (정사각행렬)이고 정규직교 행(또는 열)을 가지면:

$$PP^T = P^TP = I$$

가 성립하며, 이때 $P$를 **직교행렬**(orthogonal matrix)이라 한다.

💡 **요약**
* 정규직교 행 $\Rightarrow$ $PP^T = I_r$
* 정규직교 열 $\Rightarrow$ $P^TP = I_c$  
* 정사각행렬 + 정규직교 행(또는 열) $\Rightarrow$ 직교행렬 ($PP^T = P^TP = I$)

#### 10.7.3. 그람-슈미트 정규직교화 (Gram-Schmidt Orthonormalization)

선형독립인 벡터들을 직교하는 단위벡터들로 변환하는 알고리즘. QR 분해, 직교행렬 구성, 대칭행렬 대각화 등에 필수적으로 사용된다.

주어진 벡터 $\{\mathbf{v}_1, \mathbf{v}_2, \ldots, \mathbf{v}_n\}$에서:
1. 첫 벡터를 정규화
2. 다음 벡터에서 이전 벡터들의 성분을 제거(사영 제거)
3. 결과를 정규화
4. 반복

**알고리즘**  
**Step 1**: 첫 번째 정규직교벡터

$$\mathbf{u}_1 = \mathbf{v}_1, \quad \mathbf{q}_1 = \frac{\mathbf{u}_1}{\|\mathbf{u}_1\|}$$

**Step 2**: $k=2,3,\ldots,n$에 대해  
직교화 (제거 단계):

$$\mathbf{u}_k = \mathbf{v}_k - \sum_{i=1}^{k-1} \langle \mathbf{q}_i,\mathbf{v}_k\rangle \mathbf{q}_i$$

정규화:

$$\mathbf{q}_k = \frac{\mathbf{u}_k}{\|\mathbf{u}_k\|}$$

**증명.** 귀납적으로 $q_1,\ldots,q_{k-1}$가 정규직교이고 이전 벡터들과 span이 같다고 하자. $j<k$이면

$$\langle q_j,u_k\rangle=\langle q_j,v_k\rangle-\sum_{i<k}\langle q_i,v_k\rangle\delta_{ji}=0.$$

$u_k=0$이면 $v_k$가 이전 벡터의 span에 속하여 독립성에 모순이다. 따라서 정규화가 가능하며 $\operatorname{span}(q_1,\ldots,q_k)=\operatorname{span}(v_1,\ldots,v_k)$이다. $\square$

**결과**: $\{\mathbf{q}_1, \mathbf{q}_2, \ldots, \mathbf{q}_n\}$은 정규직교벡터들의 집합

**수식 정리**  
$k$번째 단계에서:

$$\mathbf{u}_k = \mathbf{v}_k - \sum_{i=1}^{k-1} (\mathbf{v}_k \cdot \mathbf{q}_i)\mathbf{q}_i$$

여기서 $\mathbf{v}_k \cdot \mathbf{q}_i$는 $\mathbf{v}_k$를 $\mathbf{q}_i$ 방향으로 사영한 크기.

 예제: $\mathbb{R}^3$에서 3개 벡터

주어진 벡터:

$$\mathbf{v}_1 = \begin{pmatrix} 1 \\ 0 \\ 1 \end{pmatrix}, \quad \mathbf{v}_2 = \begin{pmatrix} 1 \\ 1 \\ 0 \end{pmatrix}, \quad \mathbf{v}_3 = \begin{pmatrix} 0 \\ 
1 \\ 1 \end{pmatrix}$$

**Step 1**: 

$$
\begin{gathered}
\mathbf{u}_1 = \begin{pmatrix} 1 \\ 0 \\ 1 \end{pmatrix}, \quad \|\mathbf{u}_1\| = \sqrt{2} \\
\mathbf{q}_1 = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 \\ 0 \\ 
1 \end{pmatrix}
\end{gathered}
$$

**Step 2**:

$$
\begin{gathered}
\mathbf{v}_2 \cdot \mathbf{q}_1 = \frac{1}{\sqrt{2}}(1 + 0) = \frac{1}{\sqrt{2}} \\
\mathbf{u}_2 = \begin{pmatrix} 1 \\ 1 \\ 0 \end{pmatrix} - \frac{1}{\sqrt{2}} \cdot \frac{1}{\sqrt{2}}\begin{pmatrix} 1 \\ 0 \\ 1 \end{pmatrix} = \begin{pmatrix} 1/2 \\ 1 \\ -1/2 \end{pmatrix} \\
\|\mathbf{u}_2\| = \sqrt{1/4 + 1 + 1/4} = \sqrt{3/2} = \frac{\sqrt{6}}{2} \\
\mathbf{q}_2 = \frac{1}{\sqrt{6}}\begin{pmatrix} 1 \\ 2 \\ 
-1 \end{pmatrix}
\end{gathered}
$$

**Step 3**: 

$$
\begin{gathered}
\mathbf{v}_3 \cdot \mathbf{q}_1 = \frac{1}{\sqrt{2}}, \quad \mathbf{v}_3 \cdot \mathbf{q}_2 = \frac{1}{\sqrt{6}} \\
\mathbf{u}_3 = \begin{pmatrix} 0 \\ 1 \\ 1 \end{pmatrix} - \frac{1}{\sqrt{2}} \cdot \frac{1}{\sqrt{2}}\begin{pmatrix} 1 \\ 0 \\ 1 \end{pmatrix} - \frac{1}{\sqrt{6}} \cdot \frac{1}{\sqrt{6}}\begin{pmatrix} 1 \\ 2 \\ -1 \end{pmatrix} \\
= \begin{pmatrix} 0 \\ 1 \\ 1 \end{pmatrix} - \begin{pmatrix} 1/2 \\ 0 \\ 1/2 \end{pmatrix} - \begin{pmatrix} 1/6 \\ 1/3 \\ -1/6 \end{pmatrix} = \begin{pmatrix} -2/3 \\ 2/3 \\ 2/3 \end{pmatrix} \\
\mathbf{q}_3 = \frac{1}{\sqrt{3}}\begin{pmatrix} -1 \\ 1 
\\ 1 \end{pmatrix}
\end{gathered}
$$

**응용**  
**(1) QR 분해**

$$A = QR$$

여기서 $Q = [\mathbf{q}_1\ \mathbf{q}_2\ \cdots\ \mathbf{q}_n]$ (정규직교 열), $R$은 상삼각행렬

**(2) 정사각행렬의 직교대각화**
대칭행렬의 고유벡터들이 중근을 가질 때, 같은 고윳값의 고유벡터들을 직교화

**(3) 최소제곱 문제**

$$\arg\min_x \|Ax - b\|_2$$
QR 분해를 이용하면 $R$이 상삼각이므로 백대입으로 효율적 계산

 행렬 형태 표현

$A = [\mathbf{v}_1\ \mathbf{v}_2\ \cdots\ \mathbf{v}_n]$이면:

$$A = QR$$

여기서:
- $Q$: 정규직교화된 벡터들의 합성, 정규직교 열을 가짐 ($Q^TQ = I$)
- $R$: 상삼각행렬, $r_{ij} = \mathbf{v}_j \cdot \mathbf{q}_i$ (사영 크기)

$$R = \begin{pmatrix}
\|\mathbf{u}_1\| & \mathbf{v}_2 \cdot \mathbf{q}_1 & \mathbf{v}_3 \cdot \mathbf{q}_1 & \cdots \\
0 & \|\mathbf{u}_2\| & \mathbf{v}_3 \cdot \mathbf{q}_2 & \cdots \\
0 & 0 & \|\mathbf{u}_3\| & \cdots \\
\vdots & \vdots & \vdots & \ddots
\end{pmatrix}$$

#### 10.7.4. 직교행렬 예시

**QR 분해 (QR Decomposition)**  
행렬 $A$가 $n \times p$ 차원이고 계수 $p$ ($n \geq p$)를 가진다고 하자. 그러면 다음을 만족하는 행렬들이 존재한다:

$$A = QR$$

* $Q$: $n \times p$ 차원이며 정규직교 열을 가지는 행렬 ($Q^TQ = I_p$)
* $R$: $p \times p$ 차원 상삼각행렬 (upper triangular matrix)

**예시**: $A = \begin{pmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 0 \end{pmatrix}$

그람-슈미트 과정을 통해:

$$Q = \begin{pmatrix} \frac{1}{\sqrt{2}} & \frac{1}{\sqrt{6}} \\ 0 & \frac{2}{\sqrt{6}} \\ \frac{1}{\sqrt{2}} & -\frac{1}{\sqrt{6}} \end{pmatrix}, \quad R = \begin{pmatrix} \sqrt{2} & \frac{1}{\sqrt{2}} \\ 0 & \sqrt{\frac{3}{2}} \end{pmatrix}$$

검증: $Q^TQ = I_2$이고 $QR = A$

**헬머트 행렬 (Helmert Matrix)**  
$n \times n$ 헬머트 행렬 $H_n$은 첫 행이 $\frac{1}{\sqrt{n}}\mathbf{1}_n^T$이고, 나머지 행들이 순차적 대비(sequential contrast)를 나타내는 직교행렬이다.

3차원 헬머트 행렬의 예:

$$H_3 = \begin{pmatrix}
\frac{1}{\sqrt{3}} & \frac{1}{\sqrt{3}} & \frac{1}{\sqrt{3}} \\
\frac{1}{\sqrt{2}} & -\frac{1}{\sqrt{2}} & 0 \\
\frac{1}{\sqrt{6}} & \frac{1}{\sqrt{6}} & -\frac{2}{\sqrt{6}}
\end{pmatrix}$$

검증: 각 행의 norm이 1이고 서로 직교하므로 $H_3^TH_3 = I_3$

**기븐스 행렬 (Givens Matrix)**  
$(i,j)$ 평면에서 각도 $\theta$만큼 회전시키는 $n \times n$ 직교행렬. 단위행렬에서 $(i,i)$, $(i,j)$, $(j,i)$, $(j,j)$ 위치만 다음과 같이 변경:

$$G(i,j,\theta) = \begin{pmatrix}
1 & \cdots & 0 & \cdots & 0 & \cdots & 0 \\
\vdots & \ddots & \vdots & & \vdots & & \vdots \\
0 & \cdots & \cos\theta & \cdots & -\sin\theta & \cdots & 0 \\
\vdots & & \vdots & \ddots & \vdots & & \vdots \\
0 & \cdots & \sin\theta & \cdots & \cos\theta & \cdots & 0 \\
\vdots & & \vdots & & \vdots & \ddots & \vdots \\
0 & \cdots & 0 & \cdots & 0 & \cdots & 1
\end{pmatrix}$$

주로 QR 분해나 고윳값 계산에서 특정 성분을 0으로 만드는 데 사용된다.

**하우스홀더 행렬 (Householder Matrix)**  
정방행렬을 삼각화하는 데 유용한 또 다른 직교행렬.  
단위벡터 $v$에 대해 $v$에 수직인 초평면에 대한 반사를 나타내는 행렬:

$$H = I - 2vv^T$$

**직교행렬임을 증명**:

$$
\begin{gathered}
H^TH = (I - 2vv^T)^T(I - 2vv^T) = (I - 2vv^T)(I - 2vv^T)\\
= I - 4vv^T + 4vv^Tvv^T \\= I - 4vv^T + 4v(v^Tv)v^T \\ 
= I - 4vv^T + 4vv^T = I
\end{gathered}
$$

하우스홀더 행렬은 대칭이면서 직교행렬이므로 $H^T = H = H^{-1}$이다. 주로 벡터를 좌표축 방향으로 반사시켜 QR 분해를 수행하는 데 활용된다.

### 10.8. 제곱근 행렬 (Matrix Square Root)

정의: 정사각행렬 $A$에 대해 $B^2 = A$를 만족하는 행렬 $B$를 $A$의 제곱근 행렬이라 하고, $B = A^{1/2}$ 또는 $B = \sqrt{A}$로 표기한다.

존재성과 유일성  
**양반정치행렬의 경우**:
대칭인 양반정치행렬 $A \succeq 0$에 대해 고윳값 분해 $A = Q\Lambda Q^T$를 이용하면:

$$A^{1/2} = Q\Lambda^{1/2}Q^T$$

여기서 $\Lambda^{1/2} = \text{diag}(\sqrt{\lambda_1}, \sqrt{\lambda_2}, \ldots, \sqrt{\lambda_n})$이고, 모든 $\lambda_i\ge0$이므로 양반정치 제곱근이 존재하며 그 범위에서 유일하다.

**일반 행렬의 경우**:

- 일반적인 정사각행렬은 제곱근이 존재하지 않을 수 있다
- 제곱근이 존재하더라도 여러 개일 수 있다
- 예: $I$의 제곱근은 $I$ 뿐만 아니라 $-I$도 포함

성질  
* $(A^{1/2})^T = (A^T)^{1/2}$ (단, $A$가 대칭행렬일 때)
* $(A^{1/2})^{-1} = (A^{-1})^{1/2}$ (단, $A \succ 0$일 때)
* $(A^{1/2})^2 = A$
* $\det(A^{1/2}) = \sqrt{\det(A)}$ (단, $A\succeq0$이고 양반정치 제곱근을 택할 때)
* $A$가 양정치이고 $B$도 양정치이면, $A^{1/2}B^{1/2}$과 $B^{1/2}A^{1/2}$는 일반적으로 다르다 (교환가능하지 않음)

#### 10.8.1. 계산 방법

**방법 1: 고윳값 분해**
양정치 대칭행렬 $A$에 대해:
1. 고윳값 분해: $A = Q\Lambda Q^T$
2. 제곱근 계산: $A^{1/2} = Q\Lambda^{1/2}Q^T$

**예제**:

$$A = \begin{pmatrix} 4 & 0 \\ 0 & 9 \end{pmatrix} \Rightarrow A^{1/2} = \begin{pmatrix} 2 & 0 \\ 0 & 3 \end{pmatrix}$$

**방법 2: 뉴턴 반복** (수치 계산)
초기값 $X_0 = I$로 시작하여:

$$X_{n+1} = \frac{1}{2}\left(X_n + X_n^{-1}A\right)$$

실수 대칭 양정치행렬에서 이 초기값이면 각 고윳값에 대한 스칼라 뉴턴 반복으로 환원되어 양정치 제곱근으로 수렴한다.

**관련 분해: Cholesky 분해.** $A=LL^T$에서 $L$은 양의 대각성분을 갖는 하삼각행렬이다. 일반적으로 $L^2\ne A$이므로 행렬 제곱근과 구별한다. 다만 $LZ$의 공분산이 $LL^T=A$라는 성질로 정규분포 생성에 사용할 수 있다.

**유일성의 증명.** $B\succeq0$, $B^2=A$이면 $BA=AB$이다. 각 $A$의 고유공간은 $B$에 대해 불변이고, 그 위에서 $B^2=\lambda I$이다. $B$의 고윳값은 음이 아니므로 모두 $\sqrt\lambda$이며, 각 고유공간 위에서 $B=\sqrt\lambda I$이다. 따라서 $B=Q\Lambda^{1/2}Q^T$로 유일하다.

#### 10.8.2. 응용

**확률통계에서의 응용**:
공분산행렬 $\Sigma$가 양정치이면, $\Sigma^{1/2}$는 다변량 정규분포의 표준화에 사용된다:

$$X \sim N(\mu, \Sigma) \Rightarrow \Sigma^{-1/2}(X - \mu) 
\sim N(0, I)$$

**수치해석에서의 응용**:
행렬의 정규화(scaling)와 조건수(condition number) 개선에 사용된다.

**Gram 행렬의 제곱근**:
$A = X^TX$ (Gram 행렬)에 대해:

$$A^{1/2} = (X^TX)^{1/2}$$

이는 $X$의 특이값과 관련된다.

#### 10.8.3. 관련 행렬 함수

- **부분 고윳값**: $A^{1/3}$, $A^{1/4}$, $A^{\alpha}$ ($0 < \alpha < 1$)
- **행렬 로그**: $\log(A) = Q(\log(\Lambda))Q^T$ (양정치 대칭행렬)
- **행렬 지수**: $e^A = Q e^{\Lambda} Q^T$ (대칭행렬)

### 10.9. 정사영행렬 (Projection Matrix)

**정의**: 정사각행렬 $P$가 **정사영행렬(orthogonal projection matrix)** 이 되기 위한 필요충분조건은

$$P^2 = P \text{ 이고 } P^T = P$$

즉, 멱등이면서 대칭인 행렬이다.

**동치의 증명.** $P^2=P=P^T$이면 $Px\in\operatorname{im}P$이고

$$(Pz)^T(x-Px)=z^T(P-P^2)x=0.$$

따라서 $P$는 치역에 대한 정사영이다. 반대로 정사영은 이미 사영된 원소를 고정하므로 $P^2=P$이다. $P$의 치역과 영공간이 직교하므로 $\langle Px,y\rangle=\langle Px,Py\rangle=\langle x,Py\rangle$이고 $P^T=P$이다.

**기하학적 의미** : 정사영행렬 $P$는 벡터 $x$를 어떤 부분공간 $S$에 수직으로 투영(projection)하는 선형변환을 나타낸다. 멱등이므로, 자신의 열공간으로의 정사영 행렬이다. 
- $\text{range}(P) = S$ (사영되는 부분공간)
- $\text{null}(P) = S^\perp$ (직교여공간)
  - 즉, 사영공간의 직교여공간에 속하는 벡터만 $P$에 의해 영벡터로 사영된다.

#### 10.9.1. 정사영의 유일성과 표현

임의의 벡터 $x \in \mathbb{R}^m$에 대해 $x = x_1 + x_2$ 를 만족하는 $x_1 \in \text{Col}(A)$, $x_2 \perp \text{Col}(A)$ (즉, $x_2^T A = 0$)인 쌍 $(x_1, x_2)$가 유일하게 존재한다.

**유일성 증명**:  
$x = x_1 + x_2 = x_1' + x_2'$인 두 분해가 존재한다고 하자. 그러면:

$$x_1 - x_1' = x_2' - x_2$$

좌변은 $\text{Col}(A)$에 속하고 우변은 $\text{Col}(A)^\perp$에 속한다. 따라서:

$$x_1 - x_1' \in \text{Col}(A) \cap \text{Col}(A)^\perp = \{\mathbf{0}\}$$

그러므로 $x_1 = x_1'$이고 $x_2 = x_2'$로 유일하다.

**존재의 증명.** 열공간의 정규직교기저를 $q_1,\ldots,q_r$라 하고 $x_1=\sum_i q_i(q_i^Tx)$, $x_2=x-x_1$로 두면 $q_j^Tx_2=q_j^Tx-\sum_i\delta_{ji}q_i^Tx=0$이다. 따라서 두 성분은 원하는 공간에 각각 속한다. 이 방법은 계수가 부족한 행렬에도 적용된다.

**명시적 표현**:

$$x_1 = P_Ax, \quad x_2 = (I - P_A)x$$

여기서 $A$가 열 최대계수라고 가정한다. $P_A = A(A^TA)^{-1}A^T$는 열공간 $\text{Col}(A)$로의 정사영행렬이다.
- $x_1 \in \text{Col}(A)$: $x_1 = P_Ax = A(A^TA)^{-1}A^Tx = A\beta$ (단, $\beta = (A^TA)^{-1}A^Tx$)
- $x_2 \perp \text{Col}(A)$: $A^T x_2 = A^T(I - P_A)x = [A^T - A^TP_A]x = [A^T - A^T]x = 0$
- **기하학적 의미**: $x_1 = P_Ax$는 벡터 $x$를 열공간 $\text{Col}(A)$에 **수직으로 투영**한 것이며, $x_2 = (I - P_A)x$는 투영되지 않은 **직교 잔차 성분**을 나타낸다.
- 직교직합 공간에서 $x=x_1+x_2$로 유일하게 분해된다.

#### 10.9.2. 정사영행렬의 성질

정사영행렬 $P$에 대해 다음이 성립한다:

**성질 1: 사영의 불변성**  
$x \in \text{range}(P)$이면 $Px = x$
**증명**: $x = Pw$인 $w$가 존재하므로 $Px = P(Pw) = P^2w = Pw = x$

**성질 2: 직교성**  
모든 $x$에 대해 $(x - Px) \perp \text{range}(P)$
**증명**: $y \in \text{range}(P)$이면 $y = Pz$. 따라서:

$$(x - Px)^T y = (x - Px)^T Pz = x^TPz - x^TP^TPz = x^TPz 
- x^TPz = 0$$

**성질 3: 거리 최소성**  
$\|x - Px\| = \min_{y \in \text{range}(P)} \|x - y\|$
**증명**: $y \in \text{range}(P)$이면 $y = Pw$. $z = x - Px$라 하면:

$$\|x - y\|^2 = \|z + (Px - y)\|^2$$

$z \perp \text{range}(P)$이고 $(Px - y) \in \text{range}(P)$이므로 (피타고라스 정리):

$$\|x - y\|^2 = \|z\|^2 + \|Px - y\|^2 \geq \|z\|^2 = \|x 
- Px\|^2$$

등호는 $y = Px$일 때 성립.

**성질 4: 여사영의 정사영성**  
$P_\perp := I - P$도 정사영행렬
**증명**:

- 멱등성: $(I-P)^2 = I - 2P + P^2 = I - 2P + P = I - P$
- 대칭성: $(I-P)^T = I - P^T = I - P$

**성질 5: 고윳값**  
정사영행렬 $P$의 고윳값은 1 또는 0 (멱등성에 의해)
- 고윳값 1: $\text{range}(P)$의 방향
- 고윳값 0: $\text{null}(P) = \text{range}(I-P)$의 방향

**성질 6: 계수와 대각합의 관계**  

$$\text{rank}(P) = \text{tr}(P)$$

**증명.** 멱등행렬의 치역과 영공간의 직합에 관한 앞의 정리를 적용하면 $r(P)=\operatorname{tr}P$이다. 

#### 10.9.3. 벡터의 직교 분해

**피타고라스 정리의 일반화**: 임의의 벡터 $x$에 대해

$$\|x\|_2^2 = \|Px\|_2^2 + \|(I-P)x\|_2^2$$

**증명**: $Px$와 $(I-P)x$는 직교하므로 (성질 2에서):

$$\|x\|^2 = \|Px + (I-P)x\|^2 = \|Px\|^2 + 2(Px)^T(I-P)x + 
\|(I-P)x\|^2$$

중간항을 계산하면: 

$$(Px)^T(I-P)x = x^TP(I-P)x = x^T(P -P^2)x = 0$$

($P = P^T$, $P^2 = P$ 이용)  

#### 10.9.4. 열벡터공간으로의 정사영행렬

**열 최대계수 행렬을 통한 정사영**  
$X$가 $m \times p$ 열 최대계수 행렬 (즉, $\text{rank}(X) = p \leq m$)일 때, 정사영행렬은:

$$P_X = X(X^T X)^{-1}X^T$$

**참고: 열최대계수 행렬 (Full Column Rank Matrix)**  
$X$가 $m \times n$ 행렬일 때, $\text{rank}(X) = n \leq m$이면 $X$를 **열최대계수 행렬(full column rank matrix)** 이라고 한다.
* 모든 열벡터가 선형독립이다
* $X^TX$는 정칙이다 ($\det(X^TX) > 0$)
* $(X^TX)^{-1}$이 존재한다
* 따라서 정사영행렬 $P_X = X(X^TX)^{-1}X^T$가 유일하게 정의된다

**행 최대계수:** 
$\text{rank}(X) = m \le n$이면 $X$를 **행최대계수 행렬(full row rank matrix)** 이라 한다.

**참고: 열 최대계수 미만를 가지는 경우**  
$X$가 $m \times n$ 행렬이고 $\text{rank}(X) = r < n$일 때, 정사영행렬은 **일반화역행렬(generalized inverse)** 을 사용하여 표현된다.

**분해 방법**:  
$X = (X_1 \mid X_2)$로 분할하되:
* $X_1$: $m \times r$ 행렬이고 $\text{rank}(X_1) = r$ (최대 선형독립 열들)
* $X_2$: $m \times (n-r)$ 행렬 (나머지 열들)

**정사영행렬의 표현**:

$$P_X = X \begin{pmatrix} (X_1^T X_1)^{-1} & 0 \\ 0 & 0 
\end{pmatrix} X^T$$

열을 재배열하여 독립인 열을 앞에 둔다고 가정한다. $X=X_1[I_r\ C]$로 쓸 수 있다. $G=\operatorname{diag}((X_1^TX_1)^{-1},0)$로 두면 $XGX^T=X_1(X_1^TX_1)^{-1}X_1^T$이고 $(X^TX)G(X^TX)=X^TX$이다. 여기서 블록 대각행렬을 $(X^TX)^-$로 표기하며, 이를 $X^TX$의 **일반화역행렬(generalized inverse)** 이라 하고, 간단히 표기하면

$$P_X = X(X^TX)^- X^T$$

**성질**:

* $(X^TX)^-$는 유일하지 않다 (하지만 $X(X^TX)^-X^T$는 유일하다)
* $\text{rank}(X(X^TX)^-X^T)=r$이다. 임의의 일반화역행렬 $G$에 대해서도 $XGX^T$는 동일하다. 실제로 SVD $X=U_r\Sigma_r V_r^T$와 $(X^TX)G(X^TX)=X^TX$에서 $V_r^TGV_r=\Sigma_r^{-2}$이므로 $XGX^T=U_rU_r^T$이다.

**성질**:

* $P_X^2 = P_X$ (멱등성)
* $P_X^T = P_X$ (대칭성)
* $\text{rank}(P_X) = p$
  * TODO: 	계수가 부족한 경우에도 \(r(P_X)=p\)로 서술
* $\text{range}(P_X) = \text{Col}(X)$ (X의 열공간)
* $\text{null}(P_X) = \text{Col}(X)^\perp$ (X의 열공간의 직교여공간)

#### 10.9.5. 증명

정사영행렬 $P_X = X(X^TX)^{-1}X^T$의 유도

**Step 1**: 정사영의 정의

벡터 $y \in \mathbb{R}^m$을 $X$의 열공간 $\text{Col}(X)$에 정사영하면:

$$\hat{y} \in \text{Col}(X), \quad (y - \hat{y}) \perp \text{Col}(X)$$

기하학적으로 $\hat{y}$는 $y$에서 $\text{Col}(X)$로의 최단거리 점이다.

**Step 2**: 선형결합 표현 및 직교 조건

$\hat{y} \in \text{Col}(X)$이므로 어떤 계수벡터 $\beta$가 존재하여:

$$\hat{y} = X\beta$$

정사영의 필수조건은 잔차 $y - \hat{y}$가 $\text{Col}(X)$에 직교해야 한다는 것이다. 즉, 모든 $\text{Col}(X)$의 벡터는 $X$의 열벡터들의 선형결합이므로:

$$
\begin{gathered}
X^T(y - \hat{y}) = 0 \\
X^T(y - X\beta) = 0
\end{gathered}
$$

**Step 3**: 정규방정식 풀이

위 식을 전개하면:

$$
\begin{gathered}
X^Ty - X^TX\beta = 0 \\
X^TX\beta = X^Ty
\end{gathered}
$$

$X$가 열 최대계수 행렬이면 $X^TX$는 $p \times p$ 정칙행렬이므로 $(X^TX)^{-1}$이 존재한다. 따라서:

$$\beta = (X^TX)^{-1}X^Ty$$

**Step 4**: 정사영행렬 도출

정사영 벡터를 $\beta$ 형태로 표현하면:

$$\hat{y} = X\beta = X(X^TX)^{-1}X^Ty$$

정사영행렬은 이 변환을 나타내므로:

$$P_X = X(X^TX)^{-1}X^T$$

**Step 5**: 정사영행렬의 성질 검증

**멱등성**:

$$P_X^2 = X(X^TX)^{-1}X^T \cdot X(X^TX)^{-1}X^T = X(X^TX)^{-1}(X^TX)(X^TX)^{-1}X^T = X(X^TX)^{-1}X^T = P_X$$

**대칭성**:

$$P_X^T = [X(X^TX)^{-1}X^T]^T = X[(X^TX)^{-1}]^TX^T = X(X^TX)^{-1}X^T = P_X$$

이는 $(X^TX)^{-1}$이 대칭이기 때문이다. $X$ 자체가 대칭일 필요는 없다.

**Step 6**: 기하학적 해석

- 모든 $x \in \text{Col}(X)$에 대해: $P_X x = x$ (이미 부분공간에 있으면 불변)
- 모든 $y$에 대해: $P_X y \in \text{Col}(X)$ (사영은 항상 열공간에 속함)
- 잔차: $(I - P_X)y \perp \text{Col}(X)$ (직교 성분 보존)
- 직합 분해: $y=P_Xy+(I-P_X)y$

**증명: 정사영행렬이 열벡터공간으로의 정사영을 수행**  
$\Pi = X(X^TX)^{-1}X^T$가 $X$의 열벡터공간 $\text{Col}(X)$로의 정사영행렬임을 보이기 위해서는 다음 두 가지를 증명해야 한다:

1. **$\Pi$는 정사영행렬이다**: $\Pi^2 = \Pi$이고 $\Pi^T = \Pi$
2. **$\text{Col}(\Pi) = \text{Col}(X)$**: 사영의 치역이 $X$의 열공간과 같다

**Step 1: 정사영행렬의 성질 증명**

멱등성:

$$\Pi^2 = X(X^TX)^{-1}X^T X(X^TX)^{-1}X^T = X(X^TX)^{-1}
X^T = \Pi$$

대칭성:

$$\Pi^T = [X(X^TX)^{-1}X^T]^T = X[(X^TX)^{-1}]^T X^T = X
(X^TX)^{-1}X^T = \Pi$$

**Step 2: 열공간의 동치성 증명**  
**(1) $\text{Col}(\Pi) \subseteq \text{Col}(X)$ 증명**  
$y \in \text{Col}(\Pi)$이면 어떤 벡터 $v$에 대해:

$$y = \Pi v = X(X^TX)^{-1}X^T v$$

$X(X^TX)^{-1}X^T v = X\beta$ (단, $\beta = (X^TX)^{-1}X^T v$)로 쓸 수 있으므로:

$$y = X\beta \in \text{Col}(X)$$

따라서 $\text{Col}(\Pi) \subseteq \text{Col}(X)$

**(2) $\text{Col}(X) \subseteq \text{Col}(\Pi)$ 증명**  
$x \in \text{Col}(X)$이면 어떤 벡터 $w$에 대해 $x = Xw$이므로  

$$\Pi x = X(X^TX)^{-1}X^T Xw = X(X^TX)^{-1}(X^TX)w = Xw = x$$

즉, $\Pi x = x$이므로 $x = \Pi u \quad (\text{단, } u = x)$  
따라서 $x \in \text{Col}(\Pi)$이고, $\text{Col}(X) \subseteq \text{Col}(\Pi)$

두 포함관계로부터 $$\text{Col}(\Pi) = \text{Col}(X)$$

**기하학적 해석**  
$\Pi = X(X^TX)^{-1}X^T$는 $X$의 열벡터공간 $\text{Col}(X)$로의 정사영행렬이며:
- 모든 $x \in \text{Col}(X)$에 대해 $\Pi x = x$ (이미 부분공간에 있으면 불변)
- 모든 $y \notin \text{Col}(X)$에 대해 $\Pi y \in \text{Col}(X)$이며, $\Pi y = 0$은 $y \in \text{Col}(X)^\perp$일 때만 성립
- 직교성: $(x - \Pi x) \perp \text{Col}(X)$ (잔차는 직교)

**직교여공간 (Orthogonal Complement)**  
벡터공간 $V \subseteq \mathbb{R}^n$의 **직교여공간**:

$$V^\perp = \{x \in \mathbb{R}^n : x^T v = 0 \text{ for 
all } v \in V\}$$

**성질**  
1. $V^\perp$는 $\mathbb{R}^n$의 부분공간
2. $(V^\perp)^\perp = V$ (이중 직교 여공간)
3. $\dim(V) + \dim(V^\perp) = n$ (차원 분해)
4. $V \cap V^\perp = \{\mathbf{0}\}$ (교집합)
5. $V \oplus V^\perp = \mathbb{R}^n$ (직합 분해)
- $\text{Col}(A) \perp \text{null}(A^T)$ (열공간과 영공간(좌영공간)의 직교성)
- $\text{Row}(A) \perp \text{null}(A)$ (행공간과 영공간의 직교성)

**부분공간 연관 관계**  
행렬 $A$ ($m \times n$)에 대해:

$$
\begin{gathered}
\mathbb{R}^n = \text{Col}(A^T) \oplus \text{null}(A) = \text{Row}(A) \oplus \text{null}(A) \\

\mathbb{R}^m = \text{Col}(A) \oplus \text{null}(A^T)
\end{gathered}
$$

#### 10.9.6. 열벡터공간의 직교 분해 (Orthogonal Decomposition)

분할 설계행렬 $X$가 $n \times k$ 행렬이고 $\text{rank}(X) = k$일 때,  
다음과 같이 분할한다: $X = (X_0 \mid X_1)$
- $X_0$: $n \times r$ 열 최대계수 행렬 ($r < k$)
- $X_1$: $n \times (k-r)$ 행렬

**용어: 전체 정사영행렬**:

$$\Pi_{0,1} = X(X^TX)^{-1}X^T$$

**용어: $X_0$로의 정사영행렬**:

$$\Pi_0 = X_0(X_0^TX_0)^{-1}X_0^T$$

**용어: $X_0$에 직교하는 성분**:

$$X_{1\mid0} = (I - \Pi_0)X_1$$

**용어: $X_{1\mid0}$의 열공간으로의 정사영행렬**:

$$\Pi_{1\mid 0} = X_{1\mid0}(X_{1\mid0}^TX_{1\mid0})^{-}X_{1\mid0}^T$$

여기서 $(·)^-$는 일반화역행렬(generalized inverse)를 나타낸다.

**계수 확인.** $X_{1\mid0}c=0$이면 $X_1c\in\operatorname{Col}(X_0)$이므로 어떤 $d$에 대해 $X_1c=X_0d$이다. 전체 설계가 열 최대계수이므로 $X\begin{pmatrix}-d\\c\end{pmatrix}=0$에서 $c=d=0$이다. 따라서 잔차화된 행렬도 열 최대계수다.

**성질 1: 열공간의 동치성**  

$$\text{Col}((X_0, X_1)) = \text{Col}((X_0, X_{1\mid0}))$$

**증명**:
**(1) $\text{Col}(X_0, X_1) \subseteq \text{Col}(X_0, X_{1\mid0})$ 증명**

$Y \in \text{Col}(X_0, X_1)$이면 어떤 벡터 $\beta_0, \beta_1$에 대해:

$$Y = X_0\beta_0 + X_1\beta_1$$

이를 다음과 같이 다시 쓸 수 있다:

$$Y = X_0\beta_0 + \Pi_0 X_1\beta_1 + (I - \Pi_0)
X_1\beta_1$$

$$= X_0\beta_0 + X_0(X_0^TX_0)^{-1}X_0^T X_1\beta_1 + (I - \Pi_0)X_1\beta_1$$

$$= X_0[\beta_0 + (X_0^TX_0)^{-1}X_0^T X_1\beta_1] + X_{1\mid0}\beta_1$$

첫 번째 항은 $\text{Col}(X_0)$에 속하고, 두 번째 항은 $\text{Col}(X_{1\mid0})$에 속하므로:

$$Y \in \text{Col}(X_0, X_{1\mid0})$$

**(2) $\text{Col}(X_0, X_{1\mid0}) \subseteq \text{Col}(X_0, X_1)$ 증명**

$X_{1\mid0} = (I - \Pi_0)X_1$이고 $(I - \Pi_0)$는 멱등행렬이므로:

$$Y = X_0\alpha + X_{1\mid0}\beta = X_0\alpha + (I - 
\Pi_0)X_1\beta \in \text{Col}(X_0, X_1)$$

따라서 두 열공간이 같다: $\text{Col}(X_0, X_1) = \text{Col}(X_0, X_{1\mid0})$

**성질 2: 직교여공간 분해**

- $(X_0, X_1)$의 열공간은 $X_0$의 열공간과 $X_{1\mid0}$의 열공간의 직합(orthogonal direct sum)으로 표현된다.

$$\text{Col}(X_0, X_1) = \text{Col}(X_0) \oplus \text{Col}
(X_{1\mid0})$$

**성질 3: 정사영행렬의 분해**  

$$
\begin{gathered}
\Pi_{0,1} = \Pi_0 + \Pi_{1\mid0} \\ \Pi_0 \Pi_{1\mid0} = 
0
\end{gathered}
$$

**증명**:
성질1, 2로부터 자명하지만, 수식으로 증명하면 아래와 같다.  
분할된 정사영행렬의 성질을 이용한다. $\Pi_{0,1}$를 계산하기 위해, $(X_0, X_1)$을 블록 형태로 다루면:

$$X^TX = \begin{pmatrix} X_0^TX_0 & X_0^TX_1 \\ 
X_1^TX_0 & X_1^TX_1 \end{pmatrix}$$

역행렬은 (슈어 보수행렬 공식 사용):

$$(X^TX)^{-1} = \begin{pmatrix} (X_0^TX_0)^{-1} + (X_0^TX_0)^{-1}X_0^TX_1S^{-1}X_1^TX_0(X_0^TX_0)^{-1} & -(X_0^TX_0)^{-1}X_0^TX_1S^{-1} \\ -S^{-1}X_1^TX_0(X_0^TX_0)^{-1} & S^{-1} \end{pmatrix}$$

여기서 $S = X_{1\mid0}^TX_{1\mid0}$는 슈어 보수행렬이다.  
따라서:

$$
\begin{gathered}
\Pi_{0,1} = \begin{pmatrix} X_0 & X_1 \end{pmatrix}(X^TX)^{-1}\begin{pmatrix} X_0^T \\ X_1^T \end{pmatrix} \\ = X_0(X_0^TX_0)^{-1}X_0^T + (I - \Pi_0)X_1[X_{1\mid0}^TX_{1\mid0}]^{-1}X_{1\mid0}^T
\end{gathered}
$$

$$= \Pi_0 + \Pi_{1\mid0}$$

직교성:

$$\Pi_0 \Pi_{1\mid0} = X_0(X_0^TX_0)^{-1}X_0^T \cdot X_{1\mid0}[X_{1\mid0}^TX_{1\mid0}]^{-}X_{1\mid0}^T$$

$X_{1\mid0} = (I - \Pi_0)X_1$이므로 $X_0^T X_{1\mid0} = 0$.  
따라서 $\Pi_0 \Pi_{1\mid0} = 0$

##### 10.9.6.1. 응용: 순차적 분할 정사영

**Frisch–Waugh–Lovell 정리 (FWL)**  
회귀분석에서 $X_0$의 영향을 제거한 후 $X_1$의 영향을 추정할 때 사용:

$$\hat{\beta}_1 = (X_{1\mid0}^TX_{1\mid0})^{-1}X_{1\mid0}^T
(I - \Pi_0)Y$$

**분산 분해**  
총 변량을 $X_0$에 의한 설명 부분과 나머지 부분으로 분해:

$$Y^T\Pi_{0,1}Y = Y^T\Pi_0 Y + Y^T\Pi_{1\mid0}Y$$

이는 ANOVA나 순차적 모형 비교에서 핵심적으로 사용된다.

**부분상관(Partial correlation).** $X_1=x_1$이 하나의 열이고 $X_0$에 절편이 포함되어 있으며 두 잔차 벡터가 영이 아니면

$$r_{Y,x_1\mid X_0}=\frac{Y^TM_0x_1}{\sqrt{(Y^TM_0Y)(x_1^TM_0x_1)}},\qquad M_0=I-\Pi_0.$$

이는 선형 잔차화 이후의 표본상관이다. 일반적으로 조건부 독립이나 인과효과 식별과 동일하지 않다.

**FWL 증명.** 전체 회귀의 정규방정식에서 $X_0^T(Y-X_0\beta_0-X_1\beta_1)=0$이므로 $\beta_0=(X_0^TX_0)^{-1}X_0^T(Y-X_1\beta_1)$이다. 이를 나머지 정규방정식에 대입하면

$$X_1^TM_0(Y-X_1\beta_1)=0\implies \hat\beta_1=(X_1^TM_0X_1)^{-1}X_1^TM_0Y.$$

전체 설계가 열 최대계수이면 $X_1^TM_0X_1$도 가역이다.

#### 10.9.7. 대칭 멱등행렬의 동등 조건

$n \times n$ 실수 대칭행렬 $A, B$에 대해 다음 세 조건은 동등하다:
1. $A, B$가 멱등행렬이고 $AB = 0$
2. $A+B$가 멱등행렬이고 $\text{rank}(A+B) = \text{rank}(A) + \text{rank}(B)$
3. $A+B, A$가 멱등행렬이고 $B$는 음아닌 정부호 행렬

##### 10.9.7.1. 증명: (1) ⟹ (2)

**가정**: $A^2 = A$, $B^2 = B$, $AB = 0$

$(A+B)^2 = A^2 + AB + BA + B^2$.  
$AB = 0$이고 $A, B$가 대칭이므로 $BA = (AB)^T = 0$

따라서: $(A+B)^2 = A + B$, 즉, $A+B$는 멱등행렬이다.

**계수 조건 증명**:

$A$가 멱등행렬이면 $\text{rank}(A) = \text{tr}(A)$ (멱등행렬의 성질)  
마찬가지로 $\text{rank}(B) = \text{tr}(B)$  
$A+B$도 멱등이므로:

$$\text{rank}(A+B) = \text{tr}(A+B) = \text{tr}(A) + \text{tr}(B) = \text{rank}(A) + \text{rank}(B)$$

##### 10.9.7.2. 증명: (2) ⟹ (1)

$P=A+B$라 하면 $\operatorname{im}P\subseteq\operatorname{im}A+\operatorname{im}B$이다. 계수의 등식으로

$$r(P)\le\dim(\operatorname{im}A+\operatorname{im}B)\le r(A)+r(B)=r(P)$$

이므로 두 치역은 직합이며 $\operatorname{im}P=\operatorname{im}A\oplus\operatorname{im}B$이다. $x\in\operatorname{im}A$이면 $x\in\operatorname{im}P$이고 $Px=x$이다. 따라서 $x=Ax+Bx$의 유일성에 의해 $Ax=x$, $Bx=0$이다. 마찬가지로 $y\in\operatorname{im}B$이면 $By=y$, $Ay=0$이다. 따라서 $A^2=A$, $B^2=B$, $AB=BA=0$이다. 특히 $B$는 대칭 멱등이므로 $x^TBx=\|Bx\|^2\ge0$이다. 따라서 (3)도 성립한다.

##### 10.9.7.3. 증명: (3) ⟹ (1)

$P=A+B$라 두면 $P$와 $A$는 대칭 멱등이고 $0\preceq A\preceq P$이다. $x\in\ker P$이면

$$0\le\|Ax\|^2=x^TAx\le x^TPx=0$$

이므로 $Ax=0$이다. 따라서 $A(I-P)=0$, 즉 $AP=A$이고 전치하면 $PA=A$이다. 이제

$$B^2=(P-A)^2=P-PA-AP+A=P-A=B,\qquad AB=AP-A^2=0.$$

따라서 (1)이 성립한다. $\square$

### 12.2. 함수행렬 (Function Matrix)

#### 12.2.1. 벡터함수의 야코비 행렬 (Jacobian Matrix)

벡터함수 $\mathbf{f}: \mathbb{R}^n \rightarrow \mathbb{R}^m$, $\mathbf{f}(x) = (f_1(x), \ldots, f_m(x))^T$에 대해:

$$J_{\mathbf{f}}(x) = \frac{\partial \mathbf{f}}{\partial x^T} = \begin{pmatrix}
\frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} & \cdots & \frac{\partial f_1}{\partial x_n} \\
\frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} & \cdots & \frac{\partial f_2}{\partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial f_m}{\partial x_1} & \frac{\partial f_m}{\partial x_2} & \cdots & \frac{\partial f_m}{\partial x_n}
\end{pmatrix}$$

**예**: 극좌표 변환  
극좌표 $(r, \theta)$에서 직교좌표 $(x, y)$로의 변환:

$$
\begin{cases}
x = r\cos\theta \\
y = r\sin\theta
\end{cases}
$$

야코비 행렬:

$$
J = \begin{pmatrix}
\frac{\partial x}{\partial r} & \frac{\partial x}{\partial \theta} \\
\frac{\partial y}{\partial r} & \frac{\partial y}{\partial \theta}
\end{pmatrix}
= \begin{pmatrix}
\cos\theta & -r\sin\theta \\
\sin\theta & r\cos\theta
\end{pmatrix}
$$

야코비안(행렬식):

$$
\det(J) = \cos\theta \cdot r\cos\theta - (-r\sin\theta) \cdot \sin\theta = r\cos^2\theta + r\sin^2\theta = r
$$

**응용**: 이중적분에서 $dxdy = r \, dr d\theta$

#### 12.2.2. 헤시안 행렬 (Hessian Matrix)

스칼라 함수 $f: \mathbb{R}^n \rightarrow \mathbb{R}$의 2차 편미분 행렬:

$$H_f(x) = \frac{\partial^2 f}{\partial x \partial x^T} = \begin{pmatrix}
\frac{\partial^2 f}{\partial x_1^2} & \frac{\partial^2 f}{\partial x_1 \partial x_2} & \cdots & \frac{\partial^2 f}{\partial x_1 \partial x_n} \\
\frac{\partial^2 f}{\partial x_2 \partial x_1} & \frac{\partial^2 f}{\partial x_2^2} & \cdots & \frac{\partial^2 f}{\partial x_2 \partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial^2 f}{\partial x_n \partial x_1} & \frac{\partial^2 f}{\partial x_n \partial x_2} & \cdots & \frac{\partial^2 f}{\partial x_n^2}
\end{pmatrix}$$

**성질**:

* 연속인 2차 편미분을 가지면 헤시안은 대칭행렬이다
* $f$가 극소점을 가지면 헤시안은 양반정치이다
* $f$가 정지점에서 양정치 헤시안을 가지면 엄격한 국소 극소점이다. 역은 성립하지 않는다(예: $f(x)=x^4$).

##### 12.2.2.1. 헤시안의 양정치성 판정 조건

$H$가 $n \times n$ 대칭행렬일 때, 다음 세 조건은 **동치(equivalent)** 이다:

**조건 1**: 모든 0이 아닌 벡터 $a \in \mathbb{R}^n$에 대해 $a^T H a > 0$  
**조건 2**: $H$의 모든 고윳값이 양수이다: $\lambda_i > 0, \quad i = 1, 2, \ldots, n$  
**조건 3**: $H$의 모든 주소행렬식(principal minors)이 양수이다. 특히, **선행 주소행렬식(leading principal minors)** 이 모두 양수이다: $\det(H_1) > 0, \quad \det(H_2) > 0, \quad \ldots, \quad \det(H_n) > 0$

여기서 $H_k$는 $H$의 왼쪽 위에서 시작하는 $k \times k$ 부분행렬이다.

##### 12.2.2.2. 반대로: $\det(H) > 0$ ⟺ $a^THa > 0$ (모든 $a \neq 0$)인가?

**답: 아니다. 필요조건이지만 $n\ge2$에서는 충분조건이 아니다.**

**경우 1**: $n=2$ (2차원)  
2×2 대칭행렬 $H = \begin{pmatrix} h_{11} & h_{12} \\ h_{12} & h_{22} \end{pmatrix}$에 대해:

$$\det(H) > 0 \text{ and } h_{11} > 0 \quad \Leftrightarrow \quad a^THa > 0 \text{ (모든 } a \neq 0\text{)}$$

즉, 2차원에서는 $\det(H) > 0$에 추가로 대각원소(또는 대각합) 조건이 필요하다.

**경우 2: $n \geq 3$ (3차원 이상)**  

$$H = \begin{pmatrix} 1 & 0 & 0 \\ 0 & -1 & 0 \\ 0 & 0 & -1 \end{pmatrix}$$

이 행렬은 $\det(H) = 1 \cdot (-1) \cdot (-1) = 1 > 0$이지만, $a^THa$는 $a_1^2 - a_2^2 - a_3^2$이므로 $a = (0, 1, 0)^T$에 대해 $a^THa = -1 < 0$이다. 따라서 양정치가 아니다.

**올바른 양정치 판정 조건: 실베스터 판정법 (Sylvester Criterion)**  
대칭행렬 $H$가 양정치이기 위한 필요충분조건은 모든 **선행 주소행렬식**이 양수인 것이다:

$$\det(H_1) > 0, \quad \det(H_2) > 0, \quad \ldots, \quad \det(H_n) > 0$$

여기서:

$$H_1 = (h_{11}), \quad H_2 = \begin{pmatrix} h_{11} & h_{12} \\ h_{12} & h_{22} \end{pmatrix}, \quad \ldots, \quad H_n = H$$

**예제**: $H = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$의 양정치 판정  

$\det(H_1) = 2 > 0 \quad (✓) \\\det(H_2) = \det(H) = 2 \cdot 3 - 1^2 = 5 > 0 \quad (✓)$

따라서 $H$는 양정치이고, 모든 $a \neq 0$에 대해 $a^THa > 0$이다.

##### 12.2.2.3. 응용: 최적화에서의 의미

열린 정의역의 내부 극값점에서 1차 필요조건: $\nabla f(x^*) = 0$  
정지점에서의 2차 충분조건 (극소점):  

$$H_f(x^*) \succ 0 \text{ (양정치)}$$

이는 실베스터 판정법으로 검증하면 확실하다.

### 12.3. 비선형방정식의 반복해법

#### 12.3.1. 뉴턴-랩슨 방법 (Newton-Raphson Method)

방정식 $f(x) = 0$의 해를 구하기 위한 반복법:

$$x^{(k+1)} = x^{(k)} - \frac{f(x^{(k)})}{f'(x^{(k)})}$$

#### 12.3.2. 벡터함수의 뉴턴 방법

$\mathbf{f}(x) = 0$의 해를 구하기 위한 반복법:

$$x^{(k+1)} = x^{(k)} - J_{\mathbf{f}}(x^{(k)})^{-1}\mathbf{f}(x^{(k)})$$

여기서 $J_{\mathbf{f}}$는 야코비 행렬이다. 정사각 가역 야코비 행렬이 필요하며 수렴은 일반적으로 국소적이다.

### 12.5. 벡(Vec)과 벡하(Vech) 연산자

#### 12.5.1. 벡 연산자 (Vec Operator)

행렬 $A_{m \times n} = (a_{ij})$에 대해, 열벡터들을 차례대로 쌓아 하나의 긴 열벡터로 만드는 연산:

$$\text{vec}(A) = \begin{pmatrix} a_{11} \\ a_{21} \\ \vdots \\ a_{m1} \\ a_{12} \\ a_{22} \\ \vdots \\ a_{m2} 
\\ \vdots \\ a_{mn} \end{pmatrix}_{mn \times 1}$$

**벡 연산자의 성질**:

* $\text{vec}(A + B) = \text{vec}(A) + \text{vec}(B)$
* $\text{vec}(cA) = c\cdot\text{vec}(A)$ (스칼라 $c$)
* $\text{vec}(ABC) = (C^T \otimes A)\text{vec}(B)$
* $\text{vec}(AB) = (I \otimes A)\text{vec}(B) = (B^T \otimes I)\text{vec}(A)$
* $\text{tr}(A^TB) = \text{vec}(A)^T\text{vec}(B)$
* $\text{tr}(AZ^TBZC) = (\text{vec } Z)^T((CA)^T \otimes B)\text{vec } Z$

#### 12.5.2. 벡하 연산자 (Vech Operator)

대칭행렬 $A_{n \times n}$에 대해, 주대각선과 그 아래 원소들만 열 우선 순서로 추출하여 하나의 열벡터로 만드는 연산:

$$\text{vech}(A) = (a_{11},a_{21},\ldots,a_{n1},a_{22},\ldots,a_{n2},\ldots,a_{nn})^T_{\frac{n(n+1)}{2} \times 1}$$

**벡과 벡하의 관계**:
대칭행렬 $A$에 대해, 복제행렬(duplication matrix) $D_n$을 이용하여:

$$\text{vec}(A) = D_n \text{vech}(A)$$

여기서 $D_n$은 $n^2 \times \frac{n(n+1)}{2}$ 크기의 행렬이다.

주요 성질: **교환 항등식 (Commutation Identity)**  
: 벡-치환 행렬을 이용한 크로네커 곱의 교환

$$B \otimes A = K_{n,m}(A \otimes B)K_{p,q}$$

$A$는 $m \times p$ 행렬, $B$는 $n \times q$ 행렬

#### 12.5.3. 벡-치환 행렬 (Vec-Permutation Matrix)

$m \times n$ 행렬 $A$에 대해 $\text{vec}(A)$와 $\text{vec}(A^T)$는 같은 원소를 갖지만 순서가 다르다. 
이 순서를 바꾸는 치환행렬을 벡-치환 행렬이라 한다.

**정의**:

$$\text{vec}(A^T) = K_{m,n}\text{vec}(A)$$

를 만족하는 $mn \times mn$ 치환행렬 $K_{m,n}$을 벡-치환 행렬(vec-permutation matrix)이라 한다.

**성질**:

* $K_{m,n}^T = K_{n,m}$
* $K_{m,n}K_{n,m} = I_{mn}$ (즉, $K_{m,n}^{-1} = K_{n,m}$)
* $m=n$일 때 $K_{n,n}=K_{n,n}^T$이고 $K_{n,n}^2=I_{n^2}$이다. 직사각형에서는 일반적으로 성립하지 않는다.
* $K_{n,m}(A \otimes B) = (B \otimes A)K_{q,p}$ (단, $A$는 $m \times p$, $B$는 $n \times q$ 행렬)
* $K_{n,n}\text{vec}(A) = \text{vec}(A^T)$ (정사각행렬의 경우)


## 15. 연습문제

### 15.1. 벡터공간 연습문제

1. $\ker T$와 $\operatorname{im}T$가 부분공간임을 부분공간 판정법으로 각각 증명하라.

2. $\dim(U+W)$의 공식을 기저 확장 방법으로 상세하게 증명하라.

3. 이번 강의에서 배운 대수구조들의 관계도를 작성하라.

4. 다음의 연산이 주어진 집합이 벡터공간인지 아닌지 판단하고 이유를 설명하라.
  - 표준적인 벡터덧셈과 아래의 스칼라배가 부여된 모든 실수 (x, y, z) 튜플의 집합
  $k(x, y, z) = (k^2x, k^2y,k^2z)$
  - 표준적인 행렬덧셈과 스칼라배가 부여된 모든 $$
  \begin{pmatrix}
  a & 0 \\
  0 & b
  \end{pmatrix}$$ 꼴의 2x2 대각행렬 집합

5. 세 벡터 u=(-1, 0, 1, 2), v=(2, 1, 3, 0), w=(3, -1, 2, 5)에 대해 span(u, v, w)의 벡터인 것을 고르라.
  - (0, 0, 0, 0)
  - (2, 2, 2, 2)
  - (3, 6, 7, -12)
  - (9, 0, 11, 12)

6. $\mathbb R^4$ 부분집합 {(2, 2, -6, -2), (2, 0, -2, 1), (3, 1, -5, 0)}이 선형독립인지 판별하고, 아니라면 각 벡터를 나머지 두 벡터의 선형결합으로 표현하라.

7. $\mathbb R^3$에 대해
  - 모든 기저벡터가 단위벡터이지만 서로 직교하지 않는 기저를 제시하라.
  - 직교하지만 단위벡터만으로 이루어지지 않은 기저를 제시하라.
  - 정규직교기저를 제시하라.

### 15.3. 행렬 연습문제

1. 가우스 소거법 또는 역행렬을 이용해 다음 연립일차방정식의 해를 구하시오.  
    (1)
    $\begin{cases}
    2x + 4y - 3z = 5 \\
    x + y + 2z = 6 \\
    3x + 2y + 4z = 9
    \end{cases}$

    (2)
    $\begin{cases}
    2x + 3y - 6z = 10 \\
    x + 2y + 3z = 15
    \end{cases}$

2. $(AB)^{-1} = B^{-1}A^{-1}$임을 증명하시오.

3. 다음 행렬의 역행렬을 구하시오.
    $\begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$

4. 정사각행렬 $A$의 역행렬 $A^{-1}$에 대해
    $\det(A^{-1}) = \frac{1}{\det(A)}$임을 증명하시오.

5. 크래머 공식을 이용하여 다음 연립방정식의 해를 구하시오.
    (1) $\begin{cases} 5x + 3y = 2 \\ 4x - y = 5 \end{cases}$  
    (2) $\begin{cases} x - 2y + 3z = 8 \\ 2x + 4y - 3z = 6 \\ 3x + 4y + 6z = 30 \end{cases}$

6. $P^2=P$일 때 $\ker P=\operatorname{im}(I-P)$ 및 $\operatorname{im}P=\ker(I-P)$임을 증명하라.

7. $A^*A$와 $A$의 영공간이 같음을 증명하고 계수의 등식을 유도하라.

8. $P,Q$가 정사영행렬일 때 $P+Q$가 정사영행렬일 필요충분조건이 $PQ=0$임을 증명하라.

9. $A\succ0$에서 $d\log\det A=\operatorname{tr}(A^{-1}dA)$ 및 로그행렬식의 오목성을 증명하라.

10. $X=[X_0\ X_1]$이 열 최대계수이면 $X_1^T(I-P_{X_0})X_1\succ0$임을 증명하라.

11. 절편이 없는 회귀에서 중심화 TSS 분해가 일반적으로 성립하지 않음을 반례로 보이라.

## 16. 참고문헌

1. Sheldon Axler (2024), *Linear Algebra Done Right*, 4판, Springer. [공개 교재](https://linear.axler.net/) — 벡터공간, 선형사상, 내적, 스펙트럼 정리, 행렬식(1–3, 6–7, 9장).
2. R. A. Horn, C. R. Johnson (2013), *Matrix Analysis*, 2판, Cambridge University Press. [DOI](https://doi.org/10.1017/CBO9781139020411) — 행렬분해, 양정치성, 행렬부등식 및 고윳값.
3. K. B. Petersen, M. S. Pedersen (2012), *The Matrix Cookbook*, Technical University of Denmark. [공식 서지 및 PDF](https://www2.imm.dtu.dk/pubdb/pubs/3274-full.html) — 행렬 항등식, 역행렬, 벡터화, 행렬미분.
4. Kenneth Lange (2014), *Hadamard’s Determinant Inequality*. [공개 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC4183455/) — 아다마르 행렬식 부등식.

본문의 증명은 해당 정의와 표기 규약에 따라 직접 전개하였다.
