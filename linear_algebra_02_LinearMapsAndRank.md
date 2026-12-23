# 선형대수학 02 — 선형사상, 행렬표현과 계수

01장에서 벡터공간의 공리, 부분공간, 기저, 직합, 여부분공간과 몫공간을 정의하였다. 이 장에서는 벡터공간 사이에서 그 구조를 보존하는 사상을 연구한다. 핵심 질문은 다음과 같다. 사상의 작용을 어떻게 행렬로 표현하는가? 어떤 입력 정보가 사라지는가? 어떤 출력이 가능한가? 연립방정식의 해는 언제 존재하며 몇 개의 독립적인 자유변수를 갖는가?

## 공통 표기

- $F$는 기본적으로 $\mathbb R$ 또는 $\mathbb C$이다. 내적을 사용하지 않는 대수적 정리들은 임의의 체에서도 성립한다. 모든 벡터공간은 별도 언급이 없으면 유한차원이다.
- $V,W,U$ 등의 기저는 순서가 지정된 목록이다. $B=(v_1,\ldots,v_n)$에 대한 좌표는 $[x]_B\in F^n$인 열벡터다.
- $[T]_{C\leftarrow B}$는 정의역의 $B$-좌표를 공역의 $C$-좌표로 보내는 행렬이다.
- $A^T$는 전치, $A^*=\overline A^T$는 켤레전치다. 내적은 $\langle x,y\rangle=x^*y$로 두 번째 인수에 선형인 규약을 사용한다. 일반적인 대수적 쌍대공간은 $V^\vee$로 표기하여 켤레전치 기호와 구별한다.
- $r(T)=\dim\text{im}T$, $r(A)=\dim\text{Col}(A)$이다. 계수, 랭크(rank)는 같은 뜻이고 영차원(nullity)은 핵의 차원이다.

## 1. 선형사상의 구조

### 1.1. 선형성의 정의와 판정

**정의 1.1.** 같은 체 $F$ 위의 벡터공간 $V,W$ 사이의 함수 $T:V\to W$가 다음 조건을 만족하면 선형사상(linear map, linear transformation)이라 한다.

$$\boxed{T(au+bv)=aT(u)+bT(v)\quad(\forall u,v\in V,\ a,b\in F).}$$

이는 다음 두 성질과 동치다 (Linearity, Homogeneity).

$$T(u+v)=T(u)+T(v),\qquad T(av)=aT(v).$$

**증명.** 첫 번째 정의에서 $a=b=1$을 대입하면 가법성을, $b=0$을 대입하면 동차성을 얻는다. 반대로 두 성질을 가정하면 $T(au+bv)=T(au)+T(bv)=aT(u)+bT(v)$이다. $\square$

선형사상은 스칼라와 벡터 연산의 구조를 보존한다. 따라서

$$T(0_V)=T(0_Fv)=0_FT(v)=0_W,$$

$$T(-v)=-T(v),\qquad T\left(\sum_{i=1}^k a_iv_i\right)=\sum_{i=1}^k a_iT(v_i).$$

마지막 식은 가법성과 동차성을 유한 번 반복하면 성립한다. 영벡터의 보존은 선형성의 필요조건이지만 충분조건은 아니다.

**예제 1.1 (선형사상의 종류).**

| 사상 | 정의역과 공역 | 선형성의 확인 |
|---|---|---|
| 영사상 $O$ | $V\to W$ | $O(v)=0_W$ |
| 항등사상 $I_V$ | $V\to V$ | $I_V(v)=v$ |
| 스칼라배 사상 | $V\to V$ | $T(v)=cv$ |
| 행렬사상 | $F^n\to F^m$ | $T(x)=Ax$ |
| 평가사상 | $F[t]_{\le d}\to F$ | $T(p)=p(t_0)$ ($t_0\in F$) |
| 미분사상 | $\mathbb R[t]_{\le d}\to\mathbb R[t]_{\le d-1}$ | $T(p)=p'$ ($d\ge1$) |

평가사상의 경우 $T(ap+bq)=(ap+bq)(t_0)=ap(t_0)+bq(t_0)$이다. 미분사상도 $(ap+bq)'=ap'+bq'$로 확인할 수 있다. 항등사상과 스칼라배 사상은 일반적으로 공역을 정의역과 같은 공간으로 설정한 경우에 정의한다.

**반례 1.1.** $T(x)=Ax+b$에서 $b\ne0$이면 $T(0)=b\ne0$이므로 선형사상이 아니다. 이는 아핀사상이다. 반면 $f(x)=x^2$는 $f(0)=0$이지만 $f(2)=4\ne2f(1)=2$로 선형이 아니다.

**예제 1.2 (실수선형과 복소선형의 차이).** $T:\mathbb C\to\mathbb C$, $T(z)=\bar z$를 생각하자. 실수 $a,b$에 대해서는 $\overline{az+bw}=a\bar z+b\bar w$이므로 실수선형이다. 하지만 복소 스칼라 $i$에 대해서는

$$T(i\cdot1)=-i\ne iT(1)=i$$

이므로 복소선형이 아니다. 어떤 체 위의 선형성을 말하는지 반드시 명시해야 한다.

특히 복소내적을 두 번째 인수에 선형으로 정의하면 고정된 $u$에 대해

$$f(v)=\langle u,v\rangle=u^*v$$

는 복소선형 범함수다. 반대로 $g(v)=\langle v,u\rangle$이면

$$g(av+bw)=\bar a\,g(v)+\bar b\,g(w)$$

이므로 켤레선형이다. $u\ne0$이면 $g(iu)=-i\|u\|^2\ne i\|u\|^2=i g(u)$이므로 복소선형이 아니다. 실수 공간에서는 켤레가 성분을 바꾸지 않으므로 두 표현 모두 선형이다.

### 1.2. 핵, 상, 원상과 차이의 정보

**정의 1.2.** $T:V\to W$의 핵(kernel, null space)과 상(image, range)은 각각

$$\ker T=\{v\in V:T(v)=0_W\},\qquad\text{im}T=\{T(v):v\in V\}\subseteq W$$

이다. $w\in W$에 대해 원상은 $T^{-1}(\{w\})=\{v:T(v)=w\}$이다. 여기서 역상 표기 $T^{-1}(\{w\})$는 역함수가 존재한다는 뜻이 아니다.

**정리 1.1.** $\ker T\le V$, $\text{im}T\le W$이다.

**증명.** 두 집합 모두 영벡터를 포함한다. $u,v\in\ker T$이면 $T(au+bv)=0$이다. 또 $w_1=T(v_1),w_2=T(v_2)\in\text{im}T$이면 $aw_1+bw_2=T(av_1+bv_2)$이다. 두 집합 모두 부분공간 판정법을 만족한다. $\square$

**정리 1.2.** 임의의 $u,v\in V$에 대해

$$T(u)=T(v)\iff u-v\in\ker T.$$

**증명.** 선형성에 의해 $T(u)-T(v)=T(u-v)$이다. 두 출력이 같은 것은 $T(u-v)=0$인 것과 동치다. $\square$

따라서 핵은 단순히 0으로 보내지는 벡터의 목록만을 의미하지 않는다. 핵은 두 입력의 차이 중 출력에서 구별되지 않는 모든 차이를 나타낸다. $T(v_0)=w$이면

$$T^{-1}(\{w\})=v_0+\ker T.$$

**증명.** $T(v)=w=T(v_0)$이면 정리 1.2에 의해 $v-v_0\in\ker T$이다. 반대로 $v=v_0+k$ ($k\in\ker T$)이면 $T(v)=w+0=w$이다. $\square$

**예제 1.3.** $T:\mathbb R^3\to\mathbb R^2$, $T(x,y,z)=(x+y,z)$의 핵과 상을 구한다.

$$T(x,y,z)=0\iff x+y=0,\ z=0\iff(x,y,z)=t(1,-1,0).$$

따라서 $\ker T=\text{span}((1,-1,0))$이다. 임의의 $(a,b)$에 대해 $T(a,0,b)=(a,b)$이므로 상은 $\mathbb R^2$이다. 예를 들어 $(3,2)$의 원상은

$$T^{-1}(\{(3,2)\})=\{(3+t,-t,2):t\in\mathbb R\}.$$

서로 다른 입력들이 $(1,-1,0)$만큼 차이가 나면 동일한 출력을 갖는다.

### 1.3. 단사, 전사, 동형, 가역성

| 명칭 | 조건 |
|---|---|
| 단사(injective) | $T(u)=T(v)\Rightarrow u=v$ |
| 전사(surjective) | 모든 $w\in W$에 대해 $T(v)=w$인 $v\in V$ 존재 |
| 전단사(bijective) | 단사이며 전사 |
| 동형사상(isomorphism) | 전단사인 선형사상 |
| 자기사상(endomorphism) | $T:V\to V$인 선형사상 |
| 자기동형사상(automorphism) | 가역인 자기사상 |

**정리 1.3.** $T$가 단사일 필요충분조건은 $\ker T=\{0\}$이다. 전사일 필요충분조건은 $\text{im}T=W$이다.

**증명.** 단사이면 $T(v)=T(0)$에서 $v=0$이다. 반대로 핵이 영공간이면 $T(u)=T(v)$에서 $u-v\in\ker T$이므로 $u=v$이다. 전사의 동치는 정의로부터 성립한다. $\square$

동형사상은 두 공간의 원소 자체가 같다고 주장하는 것이 아니다. 덧셈과 스칼라배가 보존되는 일대일 대응이 존재하는 것이다. 따라서 $\mathbb R[t]_{\le2}\cong\mathbb R^3$이지만 다항식과 실수 좌표의 순서쌍은 동일한 대상이 아니다.

### 1.4. 합성과 역함수

$T:V\to W$, $S:W\to U$가 선형이면 합성 $(S\circ T)(v)=S(T(v))$도 선형이다.

$$\begin{aligned}(S\circ T)(av+bw)&=S(aT(v)+bT(w))\\&=aS(T(v))+bS(T(w)).\end{aligned}$$

**정의 1.3.** $T:V\to W$에 대해 $L:W\to V$가 $L\circ T=I_V$이면 왼쪽 역(left inverse), $R:W\to V$가 $T\circ R=I_W$이면 오른쪽 역(right inverse)이라 한다. 둘을 동시에 만족하면 역함수 $T^{-1}$이다.

**정리 1.4.** 유한차원 벡터공간 사이의 선형사상 $T$에 대해 다음이 성립한다.

1. 선형인 왼쪽 역이 존재할 필요충분조건은 $T$가 단사인 것이다.
2. 선형인 오른쪽 역이 존재할 필요충분조건은 $T$가 전사인 것이다.
3. 두 역이 존재하면 서로 같고 $T^{-1}$은 유일한 선형사상이다.

**증명.** $LT=I_V$이면 $T(u)=T(v)$에 $L$을 적용하여 $u=v$를 얻는다.  
반대로, $T:V\to W$가 단사라고 하자. $V$의 기저 $(v_1,\ldots,v_n)$에 대해

$$
\sum_{i=1}^n a_iT(v_i)=0_W
\implies T\!\left(\sum_{i=1}^n a_iv_i\right)=0_W
\implies \sum_{i=1}^n a_iv_i=0_V
\implies a_1=\cdots=a_n=0.
$$

두 번째 함의에는 $T$의 단사성을, 세 번째 함의에는 $v_i$들의 선형독립성을 사용하였다.  
따라서 $(T(v_1),\ldots,T(v_n))$은 선형독립이고 $n \leq m$이다. 이를 $W$의 기저 $(T(v_1),\ldots,T(v_n),w_{n+1},\ldots,w_m)$로 확장하면, 모든 $y\in W$는 유일하게 $y=\sum_{i=1}^n a_i T(v_i)+\sum_{j=n+1}^m b_jw_j$ 로 표현된다. 이 유일한 표현을 이용하여 $L(y):=\sum_{i=1}^n a_iv_i$ 로 정의한다. 모든 $L$이 아니라, 특수한 경우에 존재하는 경우만 보여도 명제에 위배되지 않는다. 즉 우변은 0으로 잡은 것이다. 계수 $a_i,b_j$가 유일하므로 $L$은 잘 정의된다. 또한 벡터를 더하거나 스칼라배하면 기저 좌표에도 같은 연산이 적용되므로 $L$은 선형이다.

이제 임의의 $v=\sum_i c_iv_i\in V$를 택하면 $T(v)=\sum_i (\sum_j b_jw_j)=\sum_j b_jv_j$로 정의하면 선형이고 $TRw=w$이다.
c_iT(v_i)$이다. 따라서 $L$의 정의에 의해

$$
(L\circ T)(v)=L\!\left(\sum_i c_iT(v_i)\right)
=\sum_i c_iv_i=v.
$$

모든 $v\in V$에서 성립하므로 $L\circ T=I_V$이다. $\square$

오른쪽 역이 존재하면 모든 $w$는 $T(Rw)$로 나타나므로 전사다.  
반대로 $T$가 전사라고 하자. $W$의 기저를 $(w_1,\ldots,w_m)$이라 하면, 전사성에 의해 각 $j$에 대해 $T(v_j)=w_j$인 $v_j\in V$를 하나씩 선택할 수 있다. 이제 **임의의 $w\in W$** 를 기저로 표현하면 $w=\sum_{j=1}^m b_jw_j$ 이고 계수 $b_j$는 유일하다. 이 계수를 그대로 사용해 $R(w):=\sum_{j=1}^m b_jv_j$ 로 정의한다. 이 식은 $W$의 모든 $w$에서 정의되며, 기저 좌표의 덧셈과 스칼라배를 보존하므로 $R$은 선형이다. 마지막으로

$$
T(R(w))
=T\!\left(\sum_{j=1}^m b_jv_j\right)
=\sum_{j=1}^m b_jT(v_j)
=\sum_{j=1}^m b_jw_j
=w.
$$

따라서 $T\circ R=I_W$이다.

두 역이 모두 존재하면 $L=L(TR)=(LT)R=R$이다. 유일성도 같은 합성 계산으로 얻는다. $\square$

**예제 1.4.** $A=\begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix}$는 $\mathbb R^2\to\mathbb R^3$인 단사다. $L=\begin{pmatrix}1&0&0\\0&1&0\end{pmatrix}$에 대해

$$LA=I_2,\qquad AL=\begin{pmatrix}1&0&0\\0&1&0\\1&1&0\end{pmatrix}\ne I_3.$$

따라서 왼쪽 역은 존재하지만 오른쪽 역은 존재하지 않는다. 반대로 $L$은 전사이며 $A$는 $L$의 오른쪽 역이다.

## 2. 선형사상 공간과 행렬표현

### 2.1. 기저에서의 값이 사상 전체를 결정한다

**정리 2.1 (선형확장).** $V$의 기저 $B=(v_1,\ldots,v_n)$와 임의의 $w_1,\ldots,w_n\in W$가 주어지면 $T(v_i)=w_i$를 만족하는 선형사상 $T:V\to W$가 유일하게 존재한다.

**증명.** 모든 $v\in V$를 유일하게 $v=\sum_i a_iv_i$로 표현할 수 있다. 따라서

$$T(v)=\sum_i a_iw_i$$

로 정의하면 모호하지 않다. $u=\sum_i b_iv_i$에 대해

$$T(cv+du)=\sum_i(ca_i+db_i)w_i=cT(v)+dT(u)$$

이므로 선형이다. 다른 선형사상 $S$도 $S(v_i)=w_i$를 만족하면 선형성에 의해 $S(v)=\sum_i a_iw_i=T(v)$이다. 따라서 유일하다. $\square$

기저벡터의 상들은 반드시 공역에서 독립일 필요가 없다. 독립과 생성 여부가 각각 사상의 단사성과 전사성을 결정한다.

### 2.2. 좌표사상과 동일 차원 벡터공간의 동형

기저 $B=(v_1,\ldots,v_n)$가 주어지면 좌표사상 $\phi_B:V\to F^n$은

$$\phi_B\left(\sum_i a_iv_i\right)=[v]_B=(a_1,\ldots,a_n)^T$$

로 정의된다. 기저 표현의 존재성과 유일성 및 계수의 선형성이 전단사성과 선형성을 보장한다. 역은 $\phi_B^{-1}(a)=\sum_i a_iv_i$이다.

**정리 2.2.** 두 유한차원 벡터공간 $V,W$가 동형일 필요충분조건은 $\dim V=\dim W$이다.

**증명.** 차원이 $n$으로 같으면 두 좌표사상을 이용하여 $T=\phi_C^{-1}\circ\phi_B$를 구성할 수 있다. 반대로 동형 $T$가 존재하면 $V$의 기저 $(v_i)$의 상 $(Tv_i)$는 단사성에 의해 독립이고 전사성에 의해 $W$를 생성한다. 따라서 두 기저의 원소 수가 같다. $\square$

이 정리는 뒤의 $\mathcal L(V,W)\cong F^{m\times n}$ 명제와 다른 것이다. 후자는 $V,W$의 차원이 달라도 성립한다.

### 2.3. 선형사상들의 벡터공간

**정의 2.1.** $\mathcal L(V,W)=\{T:V\to W:T\text{는 선형}\}$라 한다. 다음 점별 연산을 부여한다.

$$(S+T)(v)=S(v)+T(v),\qquad(cT)(v)=cT(v).$$

**정리 2.3.** $\mathcal L(V,W)$는 $F$-벡터공간이다.

**증명.** $S,T$가 선형이면

$$\begin{aligned}(S+T)(au+bv)&=aS(u)+bS(v)+aT(u)+bT(v)\\
&=a(S+T)(u)+b(S+T)(v),\\
(cT)(au+bv)&=caT(u)+cbT(v)=a(cT)(u)+b(cT)(v).\end{aligned}$$

따라서 닫힘을 만족한다. 영사상은 덧셈 항등원이며 $-T$는 덧셈 역원이다. 나머지 벡터공간 공리는 모든 $v$에서 $W$의 벡터공간 공리를 적용하여 증명된다. 예를 들어 $((S+T)+R)(v)=(S(v)+T(v))+R(v)=S(v)+(T(v)+R(v))=(S+(T+R))(v)$이다. $\square$

일반적으로 $S,T\in\mathcal L(V,W)$의 합성 $S\circ T$는 정의되지 않는다. $V=W$인 경우에는 자기사상들의 집합 $\mathcal L(V,V)$가 합성을 곱셈으로 갖는 대수(algebra)를 이룬다.

### 2.4. 표현행렬과 선형사상의 일대일 대응

$\dim V=n$, $\dim W=m$, $B=(v_1,\ldots,v_n)$, $C=(w_1,\ldots,w_m)$라 하자. 기저벡터의 상을

$$T(v_j)=\sum_{i=1}^m a_{ij}w_i$$

로 나타내자. 

**정의 2.2.** 표현행렬 $A$: $F^{m\times n}$의 행렬로, $j$번째 열은 $T(v_j)$의 $C$-좌표이다.

$$\boxed{[T]_{C\leftarrow B}=A=[\,[T(v_1)]_C\ \cdots\ [T(v_n)]_C\,]\in F^{m\times n}.}$$

열 $j$는 입력 기저벡터 $v_j$의 상의 출력 좌표다. 임의의 $v=\sum_j x_jv_j$에 대해

$$T(v)=\sum_j x_jT(v_j)=\sum_j\sum_i x_ja_{ij}w_i =\sum_i\left(\sum_j a_{ij}x_j\right)w_i$$

그러므로 $\boxed{[T(v)]_C=A[v]_B}$이다.

**정리 2.4 (선형사상 표현 정리).** 고정된 기저에 대해

$$\Phi:\mathcal L(V,W)\to F^{m\times n},\qquad\Phi(T)=[T]_{C\leftarrow B}$$

는 벡터공간 동형이다.

- 이 일대일 대응이 덧셈과 스칼라배도 보존한다는 것까지 증명한다.

**증명.** 각 열에서 $[(aS+bT)(v_j)]_C=a[S(v_j)]_C+b[T(v_j)]_C$이므로 $\Phi(aS+bT)=a\Phi(S)+b\Phi(T)$이다.

단사성: $\Phi(S)=\Phi(T)$이면 모든 $j$에서 $[S(v_j)]_C=[T(v_j)]_C$이다. 좌표사상의 단사성과 선형확장 정리에 의해 $S=T$이다.

전사성: 임의의 행렬 $A=(a_{ij})$에 대해

$$T_A(v_j)=\sum_i a_{ij}w_i$$

로 정의하고 선형확장하면 $\Phi(T_A)=A$이다. 따라서 전단사이고 선형이다. 역대응은 좌표사상을 이용해

$$\Psi(A)=\phi_C^{-1}\circ L_A\circ\phi_B,\qquad L_A(x)=Ax$$

로 쓸 수 있다. $\Phi\circ\Psi=I_{F^{m\times n}}$와 $\Psi\circ\Phi=I_{\mathcal L(V,W)}$가 성립한다. $\square$

따라서 $\boxed{\dim\mathcal L(V,W)=mn}$이다. $m=n$일 필요가 없다. 이것은 좌표 선택에 따라 정해지는 동형이며, 기저 없이 사상과 하나의 특정 행렬을 동일시하면 안 된다.

**예제 2.1.** $T:\mathbb R[t]_{\le2}\to\mathbb R[t]_{\le1}$, $T(p)=p'$이다. 입력 기저 $B=(1,t,t^2)$, 출력 기저 $C=(1,t)$를 선택하면

$$T(1)=0,\quad T(t)=1,\quad T(t^2)=2t,$$

$$[T]_{C\leftarrow B}=\begin{pmatrix}0&1&0\\0&0&2\end{pmatrix}.$$

예를 들어 $p=2+3t-4t^2$에 대해 $[p]_B=(2,3,-4)^T$이므로 $[T(p)]_C=(3,-8)^T$이다. 즉 $T(p)=3-8t$이다.

### 2.5. 합성과 행렬곱, 사상의 역과 역행렬

$T:V\to W$, $S:W\to U$의 기저를 각각 $B,C,D$로 고정하면

$$\boxed{[S\circ T]_{D\leftarrow B}=[S]_{D\leftarrow C}[T]_{C\leftarrow B}.}$$

이는 모든 $v$에 대해 $[S(T(v))]_D=[S]_{D\leftarrow C}[T(v)]_C=[S]_{D\leftarrow C}[T]_{C\leftarrow B}[v]_B$이기 때문이다. 행렬의 합성 순서와 사상의 합성 순서가 일치한다. 중간 공간 $W$의 기저가 서로 다르면 중간에 좌표변환이 필요하다.

$T$가 동형이고 $A=[T]_{C\leftarrow B}$라면 $[T^{-1}]_{B\leftarrow C}=A^{-1}$이다. 실제로 합성 공식과 $T^{-1}T=I_V$, $TT^{-1}=I_W$을 적용하면 두 행렬의 곱이 양쪽 항등행렬이다.

**예제 2.2 (미분의 합성).** $D_1:\mathbb R[t]_{\le3}\to\mathbb R[t]_{\le2}$와 $D_2:\mathbb R[t]_{\le2}\to\mathbb R[t]_{\le1}$을 각각 미분사상으로 놓는다. 단항식 기저에서

$$A=\begin{pmatrix}0&1&0&0\\0&0&2&0\\0&0&0&3\end{pmatrix},\qquad B=\begin{pmatrix}0&1&0\\0&0&2\end{pmatrix},$$

$$[D_2\circ D_1]=BA=\begin{pmatrix}0&0&2&0\\0&0&0&6\end{pmatrix}.$$

따라서 $p=a+bt+ct^2+dt^3$의 이계미분은 $2c+6dt$이다. $AB$는 크기가 맞지 않아 정의되지 않는다.

## 3. 기저변환과 행렬의 동치·닮음

### 3.1. 좌표변환행렬의 방향

같은 공간 $V$의 두 기저 $B=(v_i)$, $B'=(v'_i)$에 대해

$$P_{B\leftarrow B'}=[\,[v'_1]_B\ \cdots\ [v'_n]_B\,]$$

라 하자. 이 행렬의 $j$번째 열은 새 기저벡터 $v'_j$의 기존 기저 좌표다. 즉 항등사상 $I_V$의 서로 다른 두 기저에 대한 표현행렬이다.

**정리 3.1.**

$$\boxed{[v]_B=P_{B\leftarrow B'}[v]_{B'},\qquad[v]_{B'}=P_{B\leftarrow B'}^{-1}[v]_B.}$$

**증명.** $v=\sum_j x'_jv'_j$이면 $[v]_B=\sum_j x'_j[v'_j]_B=P[v]_{B'}$이다. 두 좌표사상이 전단사이므로 $P$도 가역이며 역방향 식이 성립한다. $\square$

**예제 3.1.** 기존 기저 $B=(e_1,e_2)$, 새 기저 $B'=((1,1),(1,-1))$이면

$$P_{B\leftarrow B'}=\begin{pmatrix}1&1\\1&-1\end{pmatrix},\qquad P^{-1}=\frac12\begin{pmatrix}1&1\\1&-1\end{pmatrix}.$$

$v=(5,1)$의 새 좌표는 $(3,2)^T$이다. 검산하면 $3(1,1)+2(1,-1)=(5,1)$이다. 좌표가 변했지만 기하학적 벡터 자체가 회전하거나 이동한 것은 아니다.

### 3.2. 입력·출력 기저를 동시에 변경하는 경우

$T:V\to W$의 기존 기저가 $B,C$, 새 기저가 $B',C'$라고 하자. $A=[T]_{C\leftarrow B}$, $P=P_{B\leftarrow B'}$, $Q=P_{C\leftarrow C'}$라 놓는다.

```mermaid
flowchart TD
    X1[새 입력 좌표] -->|P| X2[기존 입력 좌표]
    X2 -->|A| Y2[기존 출력 좌표]
    Y2 -->|Q inverse| Y1[새 출력 좌표]
    X1 -->|새 표현행렬| Y1
```

**정리 3.2.** $\boxed{[T]_{C'\leftarrow B'}=Q^{-1}AP}$이다.

**증명.** $[v]_B=P[v]_{B'}$, $[T(v)]_C=A[v]_B$, $[T(v)]_{C'}=Q^{-1}[T(v)]_C$를 순서대로 대입하면 $[T(v)]_{C'}=Q^{-1}AP[v]_{B'}$이다. 이때 $Q^{-1}AP$는 새 입력 좌표를 새 출력 좌표로 보내는 행렬이므로 $[T]_{C'\leftarrow B'}=Q^{-1}AP$이다.
모든 좌표벡터에서 성립하므로 결론을 얻는다. $\square$

**예제 3.2.** $T:\mathbb R^2\to\mathbb R^3$, 표준좌표에서 $A=\begin{pmatrix}1&2\\0&1\\1&0\end{pmatrix}$, 입력 새 기저 행렬 $P=\begin{pmatrix}1&1\\0&1\end{pmatrix}$, 출력 새 기저 행렬 $Q=\text{diag}(1,2,1)$이라 하자. 그러면

$$AP=\begin{pmatrix}1&3\\0&1\\1&1\end{pmatrix},\qquad Q^{-1}AP=\begin{pmatrix}1&3\\0&1/2\\1&1\end{pmatrix}.$$

예를 들어 새 입력 좌표 $(0,1)^T$는 기존 입력 $(1,1)$을 뜻하며, 기존 출력은 $(3,1,1)$이다. 새 출력 기저에서는 $(3,1/2,1)$이다. 행렬의 둘째 열과 일치한다.

### 3.3. 자기사상의 닮음과 일반 행렬 동치

자기사상 $T:V\to V$에 대해 정의역과 공역에 동일한 기존 기저 $B$, 동일한 새 기저 $B'$를 사용하면 $Q=P$이므로

$$\boxed{[T]_{B'\leftarrow B'}=P^{-1}[T]_{B\leftarrow B}P.}$$

두 정사각행렬이 위와 같은 관계를 만족하면 서로 닮음(similar)이라고 한다. 이는 동일한 자기사상을 다른 기저에서 표현한 것이다. 고윳값, 특성다항식 등의 닮음 불변량은 05장에서 다룬다.

**예제 3.3.** 기존 행렬 $A=\begin{pmatrix}2&1\\0&3\end{pmatrix}$의 새 기저가 $((1,0),(1,1))$이면

$$P=\begin{pmatrix}1&1\\0&1\end{pmatrix},\quad AP=\begin{pmatrix}2&3\\0&3\end{pmatrix},\quad P^{-1}AP=\begin{pmatrix}2&0\\0&3\end{pmatrix}.$$

반면 일반적으로 같은 크기의 두 행렬 $A,B$가 가역행렬 $U,V$에 대해 $B=UAV$로 연결되면 행렬 동치(matrix equivalence)라고 한다. 입력과 출력 기저를 독립적으로 변경할 수 있는 상황이다. 정사각행렬에서도 $U=V^{-1}$을 요구하지 않는다. 후술할 계수 표준형에 의해 행렬 동치의 완전한 불변량은 계수다. 닮음과 다르다.

## 4. 차원정리와 제1동형정리

### 4.1. 차원정리의 직접 증명

**정의 4.1.** $T:V\to W$에 대해 $r(T)=\dim\text{im}T$, $\nu(T)=\dim\ker T$를 각각 계수(rank), 영차원(nullity)이라 한다.

**정리 4.1 (Rank–Nullity 정리).** $\dim V=n<\infty$이면

$$\boxed{n=r(T)+\nu(T).}$$

- $\text{im}T \oplus \ker T$ 인가?
  - 아니다. 커널은 입력벡터의 집합, image는 출력벡터의 집합이다.
  - $\ker T=\{v\in V:T(v)=0_W\}, \quad \text{im}T=\{T(v):v\in V\}.$

**증명.** $k=\dim\ker T$라 하고 핵의 기저를 $(u_1,\ldots,u_k)$로 선택한다. 01장의 기저 확장 정리에 의해

$$B=(u_1,\ldots,u_k,v_1,\ldots,v_{n-k})$$

를 $V$의 기저로 확장할 수 있다. 이제 $(Tv_1,\ldots,Tv_{n-k})$가 상의 기저임을 보인다.

(1) 생성성: 임의의 $y\in\text{im}T$에 대해 $y=Tx$인 $x\in V$가 존재한다. $x=\sum_i a_iu_i+\sum_j b_jv_j$로 쓰면 $Tu_i=0$이므로

$$y=\sum_i a_iTu_i+\sum_j b_jTv_j=\sum_j b_jTv_j.$$

따라서 후보 벡터들이 상을 생성한다.

(2) 독립성: $\sum_j b_jTv_j=0$이라 가정하자. 그러면 $T(\sum_j b_jv_j)=0$이고 $\sum_j b_jv_j\in\ker T$이다. 핵의 기저로 표현하면 어떤 $c_i$에 대해

$$\sum_j b_jv_j=\sum_i c_iu_i\implies\sum_j b_jv_j-\sum_i c_iu_i=0.$$

$B$의 독립성에 의해 모든 $b_j,c_i=0$이다. 따라서 후보들이 독립이고, 생성성과 함께 상의 기저가 된다. 따라서 $r(T)=n-k=n-\nu(T)$이다. $\square$

### 4.2. 단사와 전사의 차원 조건

정의역 차원 $n$, 공역 차원 $m$이라 하면 $r(T)\le m$, $r(T)\le n$이다. 차원정리에 따라

$$T\text{ 단사}\iff r(T)=n,\qquad T\text{ 전사}\iff r(T)=m.$$

따라서 $n>m$이면 단사일 수 없고, $n<m$이면 전사일 수 없다. 단, $n\le m$ 자체가 단사를 보장하거나 $n\ge m$ 자체가 전사를 보장하지는 않는다. 영사상이 반례다.

**따름정리 4.1.** $n=m$이면 단사, 전사, 전단사, 동형의 조건이 동치다. 단사이면 $r(T)=n=m$이므로 전사이고, 전사이면 $r(T)=m=n$이어서 핵의 차원이 0이다. 이는 유한차원 선형사상에 대한 정리다. 무한차원 공간에서는 예를 들어 모든 다항식의 공간 $\mathbb R[t]$에서 $p\mapsto tp$가 단사이지만 상이 상수항 0인 다항식들로 한정되어 전사가 아니다.

### 4.3. 여부분공간과 제1동형정리의 실제 구성

앞선 기저 확장 과정에서 $U=\text{span}(v_1,\ldots,v_{n-k})$를 택하면

$$V=\ker T\oplus U.$$

제한사상 $T|_U:U\to\text{im}T$는 동형이다. 실제로 $\ker(T|_U)=U\cap\ker T=\{0\}$이고 $T(V)=T(U)$이므로 단사이며 전사다. $U$는 일반적으로 유일하지 않다.

01장의 몫공간을 이용하면 여부분공간을 선택하지 않고도 사라진 정보와 도달 가능한 정보의 관계를 표현할 수 있다.

**정리 4.2 (제1동형정리).** $T:V\to W$가 선형사상이면

$$\boxed{V/\ker T\cong\text{im}T.}$$

**증명.** $K=\ker T$라 놓고 $\widetilde T:V/K\to\text{im}T$를 $\widetilde T(v+K)=Tv$로 정의한다. $v+K=v'+K$이면 $v-v'\in K$이므로 $Tv=Tv'$이다. 따라서 잘 정의된다. 몫공간 연산과 선형성에 의해

$$\widetilde T(a[v]+b[u])=T(av+bu)=a\widetilde T([v])+b\widetilde T([u]).$$

$\widetilde T([v])=0$이면 $v\in K$이므로 $[v]=K$다. 따라서 단사다. 상의 모든 원소가 $Tv$로 표현되므로 전사다. $\square$

```mermaid
flowchart LR
    V[정의역] -->|자연사영| Q[핵에 대한 몫공간]
    V -->|원래 사상| R[치역]
    Q -->|동형사상| R
```

이 정리에서 $\dim(V/K)=n-\dim K$를 적용하면 차원정리를 얻는다. 따라서 직접 기저 확장 증명과 몫공간 증명은 동일한 구조를 서로 다른 관점에서 나타낸다.

**예제 4.1.** 예제 1.3의 $T(x,y,z)=(x+y,z)$에서 $K=\text{span}((1,-1,0))$이다. $U=\text{span}(e_1,e_3)$라 놓으면

$$ (x,y,z)=-y(1,-1,0)+(x+y,0,z)$$

로 유일하게 분해된다. $T|_U(x,0,z)=(x,z)$이므로 동형이다. 몫공간에서 $\widetilde T^{-1}(a,b)=(a,0,b)+K$이다. 만약 다른 원상 $(a+t,-t,b)$를 선택해도 같은 코셋이므로 역이 모호하지 않다.

## 5. 가우스 소거법과 연립방정식
TODO: 행/렬 공간과 rank, 그리고 그 기저 찾는 방법, 관련 Thm.들 스스로 설명하기

이제 연립방정식 $Ax=b$를 다루기 위해 행렬을 직접 조작하는 방법을 소개한다. 이 장에서는 선형사상과 행렬의 관계를 이용하여 해집합을 보존하는 연산을 정의하고, 이를 통해 REF와 RREF를 구하는 절차를 설명한다.

### 5.1. 기본 행연산과 기본행렬

$A\in F^{m\times n}$의 한 행을 $R_i$라 쓰자. 기본 행연산은 다음 세 종류다.

| 행연산 | 역연산 | 조건 |
|---|---|---|
| $R_i\leftrightarrow R_j$ | 행 교환 (피보팅) | $i\ne j$ |
| $R_i\leftarrow cR_i$ | $R_i\leftarrow c^{-1}R_i$ | $c\ne0$ |
| $R_i\leftarrow R_i+cR_j$ | $R_i\leftarrow R_i-cR_j$ | $i\ne j$ |

**정의 5.1.** $I_m$에 기본 행연산 하나를 적용한 행렬을 기본행렬(elementary matrix)이라 한다. 행렬단위 $E_{ij}$를 이용하면 행 덧셈 연산의 기본행렬은 $I_m+cE_{ij}$이다. $i\ne j$이면 $E_{ij}^2=0$이므로

$$(I_m+cE_{ij})(I_m-cE_{ij})=I_m.$$

따라서 가역이다. 스칼라배와 교환에 대응하는 기본행렬도 각각 표의 역연산에 의해 가역이다.

**예제 5.1.** $A=\begin{pmatrix}1&2\\3&4\end{pmatrix}$에 $R_2\leftarrow R_2-3R_1$을 적용할 때

$$E=\begin{pmatrix}1&0\\-3&1\end{pmatrix},\quad EA=\begin{pmatrix}1&2\\0&-2\end{pmatrix},\quad E^{-1}=\begin{pmatrix}1&0\\3&1\end{pmatrix}.$$

즉 행연산은 가역행렬의 왼쪽 곱셈으로 나타난다. 열연산은 대응하는 기본행렬을 오른쪽에 곱한다. 예를 들어 $C_j\leftarrow C_j+cC_i$는 $A(I_n+cE_{ij})$이다.

**정리 5.1 (해집합 보존).** 가역 $E\in F^{m\times m}$에 대해

$$Ax=b\iff EAx=Eb.$$

**증명.** 정방향은 양변에 $E$를 곱하고, 역방향은 $E^{-1}$을 곱한다. $\square$

따라서 확대행렬 $[A\mid b]$ 전체에 같은 행연산을 적용해야 한다. 계수행렬만 변경하고 우변을 그대로 두면 일반적으로 해집합이 달라진다.

### 5.2. REF와 RREF의 정의

**정의 5.2.** 행사다리꼴(row echelon form, REF)은 다음을 만족한다.

1. 모든 영행은 비영행보다 아래에 있다.
2. 각 비영행의 첫 비영성분(피벗)이 아래 행으로 갈수록 엄격히 오른쪽에 있다.
3. 각 피벗 아래의 성분은 모두 0이다(2번에서 따라온다).

**정의 5.3.** 기약행사다리꼴(reduced row echelon form, RREF)은 REF이면서 각 피벗이 1이고 그 피벗 열의 다른 모든 성분이 0인 행렬이다.

예를 들어

$$R_1=\begin{pmatrix}2&4&1&3\\0&0&5&1\\0&0&0&0\end{pmatrix},\qquad R_2=\begin{pmatrix}1&2&0&7/5\\0&0&1&1/5\\0&0&0&0\end{pmatrix}$$

에서 $R_1$은 REF이고 $R_2$는 그 RREF이다. 피벗 열은 첫째 및 셋째 열이며 비피벗 열은 둘째 및 넷째 열이다. 피벗이 모두 주대각선에 있을 필요는 없다.

### 5.3. 가우스 소거와 가우스–조던 소거의 절차

가우스 소거는 REF를 구한 뒤 뒤쪽 식부터 대입하는 방식이다. 가우스–조던 소거는 피벗 위까지 제거하여 RREF를 얻는다.

1. 아직 처리하지 않은 행들에서 가장 왼쪽에 비영성분이 있는 열을 찾는다.
2. 그 열의 비영성분을 가진 행을 현재 피벗 행 위치로 교환한다.
3. 피벗 아래에 있는 성분을 해당 행의 배수를 빼서 0으로 만든다.
4. 다음 행과 오른쪽 열들에 같은 과정을 반복한다. 모든 남은 성분이 0이면 종료한다.
5. RREF가 필요하면 각 피벗 행을 피벗으로 나누고, 마지막 피벗부터 위쪽 성분을 제거한다.

모든 나눗셈은 비영 피벗에 대해서만 수행한다. 유한차원에서 피벗마다 행 위치가 하나씩 내려가므로 과정은 유한 단계로 종료한다. 실제 부동소수점 계산에서는 매우 작은 피벗으로 나눌 때 생기는 수치오차를 줄이기 위해 피벗 선택 전략을 사용한다. 이 장은 정확한 체 연산에 대한 대수적 소거를 다룬다.

**예제 5.2.**

$$\left[\begin{array}{cc|c}1&2&5\\2&3&8\end{array}\right]\xrightarrow{R_2-2R_1}\left[\begin{array}{cc|c}1&2&5\\0&-1&-2\end{array}\right]\xrightarrow{-R_2}\left[\begin{array}{cc|c}1&2&5\\0&1&2\end{array}\right]\xrightarrow{R_1-2R_2}\left[\begin{array}{cc|c}1&0&1\\0&1&2\end{array}\right].$$

따라서 $(x,y)=(1,2)$이다. 역행렬 $\begin{pmatrix}-3&2\\2&-1\end{pmatrix}$을 직접 구하여 우변에 곱해도 같은 해를 얻는다.

### 5.4. 피벗, 자유변수와 일반해
**예제 5.3.** $A=\begin{pmatrix}1&2&1\\2&4&2\end{pmatrix}$, $b=(3,6)^T$에 대해

$$[A\mid b]\longrightarrow\left[\begin{array}{ccc|c}1&2&1&3\\0&0&0&0\end{array}\right].$$

첫 번째 변수 $x_1$은 피벗변수이고 $x_2,x_3$은 자유변수다. $x_2=s,x_3=t$를 임의로 정하면

$$x_1=3-2s-t,\qquad x=\begin{pmatrix}3\\0\\0\end{pmatrix}+s\begin{pmatrix}-2\\1\\0\end{pmatrix}+t\begin{pmatrix}-1\\0\\1\end{pmatrix}.$$

두 방향벡터는 동차방정식 $Ax=0$의 해이며 독립이다. 따라서 해집합은 특수해 하나에 핵의 방향을 더한 아핀평면이다. 반대로 $b=(3,7)^T$이면 소거 후 마지막 행이 $[0\ 0\ 0\mid1]$이므로 해가 없다.

일반적으로 $A$의 RREF에서 피벗 열 인덱스를 $p_1,\ldots,p_r$, 자유 열 인덱스를 $f_1,\ldots,f_{n-r}$라 하자. 일관된 확대행렬의 식은

$$x_{p_i}+\sum_{j=1}^{n-r}R_{i,f_j}x_{f_j}=c_i\quad(i=1,\ldots,r)$$

이다. 자유변수를 모두 0으로 놓으면 특수해를 얻는다. $Ax=0$에서는 자유변수 $x_{f_j}$ 하나만 1이고 나머지가 0인 해 $z_j$를 각각 구한다. 그러면 일반 동차해는 $\sum_jt_jz_j$이다. 자유변수 부분이 표준기저이므로 $z_j$들은 독립이며 모든 동차해를 생성한다. 따라서 $\dim\ker A=n-r$이다. 이것은 차원정리와도 일치한다.

### 5.5. 가해성(Solvability), 유일성(Uniqueness)과 계수 조건

**정리 5.2 (Rouché–Capelli 정리).** $A\in F^{m\times n}$, $b\in F^m$에 대해

$$\boxed{Ax=b\text{ 가해}\iff b\in\text{Col}(A)\iff r(A)=r([A\mid b]).}$$

- $A$의 칼럼공간으로 $b$를 만들 수 있는지를 표현한것

**증명.** $A=[a_1\ \cdots\ a_n]$이면 $Ax=\sum_j x_ja_j$이다. 따라서 해의 존재성은 $b$가 열들의 선형결합이라는 것과 동치다. 한편 $\text{Col}([A\mid b])=\text{Col}(A)+\text{span}(b)$이고 $\text{Col}(A)$가 그 부분공간이다. $b\in\text{Col}(A)$이면 두 공간이 같다. 반대로 차원이 같으면 포함관계와 유한차원 차원정리에 의해 같은 공간이므로 추가된 열 $b$도 $\text{Col}(A)$에 속한다. $\square$

| 조건 | 결과 |
|---|---|
| $r([A\mid b])>r(A)$ | 해 없음 |
| $r([A\mid b])=r(A)=n$ | 유일해 |
| $r([A\mid b])=r(A)<n$ | 자유변수 $n-r(A)$개인 해집합 |

마지막 경우 $F=\mathbb R,\mathbb C$이면 무한히 많은 해가 존재한다. 유한체 $F$의 원소 수가 $q$이면 정확히 $q^{n-r(A)}$개의 해를 갖는다. 이는 해집합이 $x_0+\ker A$이고 핵의 좌표를 자유롭게 선택할 수 있기 때문이다.

과잉결정($m>n$)이라는 말은 해가 없다는 뜻이 아니다. 예를 들어 $x=1$, $2x=2$에는 유일해가 있다. 과소결정($m<n$)이라는 말도 해가 항상 존재한다는 뜻이 아니다. 예를 들어 $0x+0y=1$에는 해가 없다.

### 5.6. 역행렬의 가우스–조던 계산

정사각행렬 $A$에 대해 $[A\mid I_n]$을 소거하여 $[I_n\mid B]$가 되었다면 $E_k\cdots E_1A=I_n$이고 $E_k\cdots E_1I_n=B$이므로 $B=A^{-1}$이다. $A$가 가역일 필요충분조건은 $A$의 RREF가 $I_n$인 것이다. 실제로 가역이면 핵이 영공간이어서 피벗이 $n$개이고, 반대로 RREF가 $I_n$이면 가역 기본행렬의 곱으로 $A$를 항등행렬로 변환할 수 있다.

**예제 5.4.**

$$\begin{aligned}
\left[\begin{array}{cc|cc}2&1&1&0\\1&3&0&1\end{array}\right]&\xrightarrow{R_1\leftrightarrow R_2}\left[\begin{array}{cc|cc}1&3&0&1\\2&1&1&0\end{array}\right]\\
&\xrightarrow{R_2-2R_1}\left[\begin{array}{cc|cc}1&3&0&1\\0&-5&1&-2\end{array}\right]\\
&\xrightarrow{-R_2/5}\left[\begin{array}{cc|cc}1&3&0&1\\0&1&-1/5&2/5\end{array}\right]\\
&\xrightarrow{R_1-3R_2}\left[\begin{array}{cc|cc}1&0&3/5&-1/5\\0&1&-1/5&2/5\end{array}\right].
\end{aligned}$$

따라서 역행렬은 $\frac15\begin{pmatrix}3&-1\\-1&2\end{pmatrix}$이다. 실제 수치해법에서 $Ax=b$만 풀 목적이라면 역행렬 전체를 명시적으로 계산하는 대신 소거 또는 분해를 이용하는 것이 일반적이다.

## 6. 행계수와 열계수 및 네 기본 부분공간

### 6.1. 행공간과 열공간의 정확한 정의

$A=(a_{ij})\in F^{m\times n}$에 대해 다음 두 공간을 정의한다.

$$\text{Col}(A)=\{Ax:x\in F^n\}\le F^m,$$

$$\text{Row}_{\mathrm{alg}}(A)=\text{im}A^T\le F^n.$$

두 번째 공간은 행벡터를 **전치하여 열벡터로 표기한 것**의 생성공간이다. 복소수에서도 대수적 행공간은 켤레 없이 전치한다. 반면 표준 복소내적에서 핵의 직교여공간으로 등장하는 공간은 $\text{im}A^*$이다. 실수에서는 이 둘이 같지만 복소수에서는 일반적으로 다른 집합이다. 이 장에서는 기호를 명확하게 구분한다.
- alg란 algebraic의 약자다. 따라서 $\text{Row}_{\mathrm{alg}}(A)$는 $A$의 행공간을 의미한다.

**정리 6.1.** 가역 $E\in F^{m\times m}$에 대해 $R=EA$이면 다음이 성립한다.

$$\text{Row}_{\mathrm{alg}}(R)=\text{Row}_{\mathrm{alg}}(A),\quad\ker R=\ker A,\quad\text{Col}(R)=E\text{Col}(A).$$

**증명.** $R$의 각 행은 $A$의 행들의 선형결합이며 $A=E^{-1}R$이므로 반대도 성립한다. 따라서 행공간은 같다. $Rx=EAx=0\iff Ax=0$이므로 핵도 같다. $\text{Col}(R)=\{EAx:x\in F^n\}=E\text{Col}(A)$이다. $E$가 가역이므로 열공간의 차원은 유지되지만 부분공간 자체가 반드시 같지는 않다. $\square$

- 행계수: $\dim\text{Row}_{\mathrm{alg}}(A)$
- 열계수: $\dim\text{Col}(A)$

**반례 6.1.** $A=\begin{pmatrix}1&1\\1&1\end{pmatrix}$에서 $R_2-R_1$을 적용하면 $R=\begin{pmatrix}1&1\\0&0\end{pmatrix}$이다. $\text{Col}(A)=\text{span}((1,1))$이고 $\text{Col}(R)=\text{span}((1,0))$이므로 서로 다른 직선이다. 그러나 열계수는 둘 다 1이다.

### 6.2. 행계수와 열계수의 일치

**정리 6.2 (행계수–열계수 정리).** 모든 행렬 $A\in F^{m\times n}$에 대해

$$\boxed{r(A)=\dim\text{Col}(A)=\dim\text{Row}_{\mathrm{alg}}(A)=r(A^T).}$$

**증명.** $A$를 기본 행연산으로 RREF $R$로 변환하고 피벗 수를 $r$이라 하자. $R$의 비영행은 $r$개이며 피벗 열에서 $r\times r$ 단위행렬을 이룬다. 비영행들의 선형결합이 0이면 각 피벗 열을 확인하여 대응하는 계수가 모두 0임을 얻는다. 따라서 행공간의 기저는 비영행의 전치 목록이며 차원은 $r$이다.

피벗 열들은 처음 $r$개 성분에서 표준기저이고 나머지 $m-r$개 성분이 0인 열벡터다. 모든 비피벗 열도 마지막 $m-r$개 성분이 0이므로 피벗 열의 선형결합이다. 따라서 $R$의 열공간 차원도 $r$이다. 정리 6.1에 의해 행공간과 열공간의 차원이 모두 보존되므로 $A$에서도 두 계수는 같다. $\square$

**따름정리.** $r(A)$는 $A$의 RREF에서 피벗 개수다. 복소수에서는 켤레가 독립성을 보존하므로 $r(A^*)=r(A^T)=r(A)$이다. 실제로 $\sum_j c_j\bar a_j=0\iff\sum_j\bar c_ja_j=0$이다.

### 6.3. RREF의 유일성

**정리 6.3.** 같은 크기의 두 행렬이 행 동치(row equivalent), 즉 가역 기본 행연산으로 서로 변환 가능하면 동일한 RREF를 갖는다.

**증명.** 두 RREF $R,S$가 행 동치라 하자. 각 첫 $j$개 열만 취한 행렬도 같은 왼쪽 가역행렬로 연결되므로 그 열계수가 같다. RREF에서 첫 $j$개 열의 계수는 그 안에 포함된 피벗 개수와 같다. 이는 각 비피벗 열이 앞쪽 피벗 열의 결합이고, 피벗 열들은 독립이기 때문이다. 그러므로 $j=1,\ldots,n$에서 피벗의 누적 개수가 동일하며 피벗 위치 $p_1,\ldots,p_r$가 같다.

두 RREF의 비영행 목록은 같은 행공간의 기저다. $S$의 $i$번째 비영행을 $R$의 비영행들의 선형결합으로 표현하자. 피벗 열들만 비교하면 각 목록은 $I_r$을 이루므로 그 계수 목록은 $i$번째 표준단위벡터다. 따라서 $S$의 $i$번째 행은 $R$의 $i$번째 행과 같다. 영행의 수도 같으므로 $R=S$이다. $\square$

따라서 소거 과정에서 행 교환이나 스칼라배 순서는 달라질 수 있지만 최종 RREF는 유일하다. 일반 REF는 유일하지 않다.

같은 크기의 두 행렬은 행공간이 같을 때에만 행 동치이다. 역방향을 보이려면 각 행렬을 RREF로 변환한다. 두 RREF의 행공간이 같다면 첫 $j$개 성분으로 제한한 행공간의 차원도 모든 $j$에 대해 같다. 이는 각각 첫 $j$개 열을 취한 행렬의 행계수, 즉 열계수와 같다. 따라서 위 유일성 증명과 마찬가지로 피벗 위치가 같고, 각 피벗 열의 단위행렬 성질에 의해 대응하는 비영행 전체가 같다. 결국 동일한 RREF를 거쳐 두 행렬을 서로 행연산으로 변환할 수 있다.

### 6.4. 네 기본 부분공간의 관계

실수·복소수 표준내적 공간에서 행렬 $A:F^n\to F^m$에 대해 다음 네 공간을 사용한다. 복소수의 경우 행공간을 내적에 대응시키기 위해 켤레전치의 열공간으로 명시한다.

| 명칭 | 공간 | 주변 공간 | 차원 |
|---|---|---|---|
| 열공간 | $\text{im}A$ | $F^m$ | $r$ |
| 좌영공간 (left null space) | $\ker A^*$ | $F^m$ | $m-r$ |
| 내적에 대응하는 행공간 | $\text{im}A^*$ | $F^n$ | $r$ |
| 영공간 | $\ker A$ | $F^n$ | $n-r$ |

차원 공식은 차원정리와 $r(A)=r(A^*)$에서 성립한다. 아래의 직교관계는 04장에서 더 일반적인 내적에 대해 학습한다.

**정리 6.4 (네 기본 부분공간의 직교관계).**

$$\boxed{(\text{im}A)^\perp=\ker A^*,\qquad (\text{im}A^*)^\perp=\ker A.}$$

**증명.** $y\in(\text{im}A)^\perp$인 것은 모든 $x\in F^n$에 대해 $\langle Ax,y\rangle=x^*A^*y=0$이라는 뜻이다. 특히 $x=A^*y$를 대입하면 $\|A^*y\|^2=0$이므로 $A^*y=0$이다. 반대로 $A^*y=0$이면 모든 $x$에 대해 해당 내적이 0이다. 따라서 첫 번째 등식이 성립한다. $A^*$에 같은 정리를 적용하고 $(A^*)^*=A$를 이용하면 두 번째 등식을 얻는다. $\square$

각 직교쌍의 교집합은 영공간이고 차원 합이 주변 공간의 차원과 같다. 따라서

$$F^n=\text{im}A^*\oplus_\perp\ker A,\qquad F^m=\text{im}A\oplus_\perp\ker A^*.$$

```mermaid
flowchart TD
    X[입력 공간] --> R[행공간 성분]
    X --> N[영공간 성분]
    R -->|동형| C[열공간]
    N -->|A| Z[영벡터]
    Y[출력 공간] --> C
    Y --> L[좌영공간]
```

$A$는 입력 공간의 핵 성분을 소실시키며, 핵의 직교여공간을 열공간으로 동형적으로 보낸다. 실제로 그 제한의 핵은 0이고, 임의의 입력을 위 직교분해로 나타낼 수 있으므로 상은 열공간 전체다. 출력 공간 중 좌영공간의 비영 성분은 $Ax$로 생성할 수 없다. 이는 최소제곱에서 설명 가능한 성분과 잔차 성분을 구별하는 출발점이다.

**예제 6.1 (복소 행공간의 주의점).** $A=(1\ \ i)$를 생각하자. $\ker A=\text{span}((-i,1)^T)$이다. $\text{im}A^T=\text{span}((1,i)^T)$이고 $\text{im}A^*=\text{span}((1,-i)^T)$이다. 이 두 직선은 다르다. 실제로

$$ (1,i)^*(-i,1)^T=-2i\ne0,\qquad (1,-i)^*(-i,1)^T=0.$$

따라서 복소수에서 핵에 직교하는 공간은 켤레전치에 대응하는 행공간이다.

### 6.5. 네 부분공간의 기저 계산

1. $R=\text{RREF}(A)$의 피벗 위치를 찾는다.
2. 열공간의 기저는 **원래 $A$의 피벗 열**이다. 왜냐하면 $R=EA$에서 $E$가 가역이므로 열들 사이의 모든 선형결합 관계가 보존되기 때문이다.
3. 대수적 행공간의 기저는 $R$의 비영행을 전치하여 얻는다. 복소 내적에 대응하는 행공간의 기저는 이 비영행들을 켤레전치한 것이다.
4. 영공간의 기저는 자유변수 하나씩 1로 정하여 얻은 해들이다.
5. 좌영공간의 기저는 $A^*y=0$을 풀어서 구한다. 또는 $[A\mid I_m]\to[R\mid E]$에서 $R$의 영행에 대응하는 $E$의 행을 켤레전치하면 된다. 이 행들의 곱 $EA$가 0이므로 좌영공간에 속하고 가역 $E$의 행들은 독립이다. 후보 개수가 $m-r$이므로 기저다.

**예제 6.2.** $A=\begin{pmatrix}1&2&1\\2&4&2\end{pmatrix}$에 대해 $R=\begin{pmatrix}1&2&1\\0&0&0\end{pmatrix}$이고 $r=1$이다.

$$\begin{aligned}
\text{Col}(A)&=\text{span}((1,2)^T),\\
\text{im}A^T&=\text{span}((1,2,1)^T),\\
\ker A&=\text{span}((-2,1,0)^T,(-1,0,1)^T),\\
\ker A^T&=\text{span}((-2,1)^T).
\end{aligned}$$

두 핵의 기저를 실제로 행렬에 곱하면 모두 0이다. 네 차원은 각각 1,1,2,1이다. $\dim F^3=1+2$, $\dim F^2=1+1$이다.

표준 내적에서 $b\in\text{Col}(A)$인 것은 $b\perp\ker A^*$와 동치다. 이 예에서 $Ax=b$가 풀리려면 $(-2,1)\cdot b=0$, 즉 $b_2=2b_1$이어야 한다. 확대행렬로 계산한 가해조건과 정확히 일치한다.

**예제 6.3.** $A=\begin{pmatrix}1&2&1\\2&4&2\\1&2&3\end{pmatrix}$에 대해 $R=\begin{pmatrix}1&2&0\\0&0&1\\0&0&0\end{pmatrix}$이고 $r=2$이다.

$$\begin{aligned}
\text{Col}(A)&=\text{span}((1,2,1)^T,(2,4,2)^T),\\
\text{im}A^T&=\text{span}((1,2,0)^T,(0,0,1)^T),\\
\ker A&=\text{span}((-2,1,0)^T),\\
\ker A^T&=\text{span}((-1,0,1)^T).
\end{aligned}$$


## 7. 선형범함수, 쌍대공간과 쌍대사상

- 범함수(functional)는 함수를 입력으로 받아 스칼라(보통 실수나 복소수)를 출력하는 함수
- 쌍대공간(dual space)은 모든 선형범함수의 집합
- 쌍대기저(dual basis)는 주어진 기저에 대응하는 쌍대공간의 기저
    - 쌍대사상(dual map)은 선형사상 $T:V\to W$에 대해 $T^\vee:W^\vee\to V^\vee$를 정의한다.

### 7.1. 선형범함수 (linear functional)

**정의 7.1.** $V$에서 스칼라 체 $F$로 가는 선형사상 $f:V\to F$를 선형범함수라 한다. 입력은 벡터이고 결과는 스칼라다.

$$f(au+bv)=af(u)+bf(v).$$

행렬사상에서 출력 차원이 1인 경우가 대표적이다. $f:F^n\to F$라면 표준기저에 대한 표현행렬은 한 행을 갖는다.

$$f(x)=c_1x_1+\cdots+c_nx_n=c^Tx.$$

실수뿐 아니라 복소수에서도 이 표현은 $x$에 대한 선형이다. 여기서 $c^Tx$는 켤레를 취하지 않는 대수적 표현이다.

**예제 7.1.** $f:\mathbb R[t]_{\le2}\to\mathbb R$을 $f(p)=p(1)+2p'(0)$이라 하자. $p=a+bt+ct^2$이면

$$f(p)=(a+b+c)+2b=a+3b+c.$$

기저 $(1,t,t^2)$에 대한 표현행렬은 $(1\ 3\ 1)$이다. 핵의 조건은 $a=-3b-c$이므로

$$\ker f=\text{span}(t-3,t^2-1).$$

두 생성벡터의 차수가 다르므로 독립이다. $f(1)=1$이므로 상은 $\mathbb R$이고 $r(f)=1$, 영차원은 2이다. 모든 비영 선형범함수는 공역 차원이 1이므로 전사이며 핵은 여차원 1인 부분공간이다.

### 7.2. 쌍대공간과 쌍대기저

**정의 7.2.** 벡터공간 $V$의 대수적 쌍대공간(algebraic dual space)은

$$\boxed{V^\vee=\mathcal L(V,F)}$$

이다. 원소는 $V$의 벡터가 아니라 $V$ 위에서 작용하는 선형범함수다. 점별 덧셈과 스칼라배를 사용한다. 문헌에서는 $V^*$ 또는 $V'$로도 표기한다.

기저 $B=(v_1,\ldots,v_n)$를 고정하자. 각 $j$에 대해 좌표를 추출하는 함수 $v^j$를

$$v^j\left(\sum_{i=1}^n a_iv_i\right)=a_j$$

로 정의한다. $v^j$는 선형이고 $v^j(v_i)=\delta_{ji}$이다. 여기서 위첨자 $j$는 거듭제곱이 아니라 쌍대기저의 인덱스다.

**정리 7.1 (쌍대기저).** $(v^1,\ldots,v^n)$는 $V^\vee$의 기저이며, 모든 $f\in V^\vee$는 다음처럼 유일하게 표현된다.

$$\boxed{f=\sum_{j=1}^n f(v_j)v^j,\qquad\dim V^\vee=\dim V.}$$

**증명.** 임의의 $v=\sum_i a_iv_i$에 대해

$$\left(\sum_j f(v_j)v^j\right)(v)=\sum_j f(v_j)a_j=f\left(\sum_j a_jv_j\right)=f(v).$$

따라서 모든 범함수는 해당 목록의 결합으로 표현된다. 독립성은 $\sum_j c_jv^j=0$이라는 범함수 등식에 각각 $v_i$를 대입하면 $\sum_jc_j\delta_{ji}=c_i=0$이므로 성립한다. 따라서 기저이며 차원은 $n$이다. $\square$

**예제 7.2.** $V=\mathbb R^2$, $B=(b_1,b_2)=((1,1),(1,-1))$이라 하자. $v=(x,y)=a b_1+b b_2$이면

$$a=(x+y)/2,\qquad b=(x-y)/2.$$

쌍대기저는 $b^1(x,y)=(x+y)/2$, $b^2(x,y)=(x-y)/2$이다. 예를 들어 $b^1(b_1)=1$, $b^1(b_2)=0$이다. $f(x,y)=3x+y$이면

$$f(b_1)=4,\quad f(b_2)=2,\qquad f=4b^1+2b^2.$$

이를 전개하면 $4(x+y)/2+2(x-y)/2=3x+y$이다.

**기저변환과 쌍대기저.** $P=P_{B\leftarrow B'}$이면 $[v]_{B'}=P^{-1}[v]_B$이다. 새 쌍대기저의 $j$번째 원소는 새 좌표의 $j$번째 성분을 추출하므로

$$ (v')^j=\sum_i(P^{-1})_{ji}v^i.$$

따라서 쌍대기저의 기존 쌍대기저에 대한 좌표들을 열로 놓은 행렬은 $P^{-T}$이다. 이는 벡터의 기저변환과 범함수의 기저변환에서 역행렬과 전치가 나타나는 이유다.

### 7.3. 쌍대사상과 전치행렬

**정의 7.3.** $T:V\to W$에 대한 쌍대사상(dual map)은

$$T^\vee:W^\vee\to V^\vee,\qquad T^\vee(g)=g\circ T$$

이다. 사상의 방향이 반대로 바뀐다는 점이 중요하다. 출력의 선형범함수를 입력의 선형범함수로 끌어오는 연산이다.

실제로 $g\circ T$는 선형이고, $(a g+b h)\circ T=a(g\circ T)+b(h\circ T)$이므로 $T^\vee$도 선형이다. $T:V\to W$, $S:W\to U$이면

$$(S\circ T)^\vee=T^\vee\circ S^\vee,$$

인데, $h\in U^\vee$에 대해 $h\circ S\circ T=(h\circ S)\circ T$이기 때문이다.

**정리 7.2 (쌍대사상의 행렬표현).** $B,C$를 $V,W$의 기저로 하고 $B^\vee,C^\vee$를 대응하는 쌍대기저라 하자. $A=[T]_{C\leftarrow B}$이면

$$\boxed{[T^\vee]_{B^\vee\leftarrow C^\vee}=A^T.}$$

**증명.** $B=(v_i),C=(w_j)$이고 $T(v_i)=\sum_j a_{ji}w_j$이다. $C^\vee$의 $j$번째 원소 $w^j$에 쌍대사상을 적용하면

$$ (T^\vee w^j)(v_i)=w^j(Tv_i)=\sum_k a_{ki}w^j(w_k)=a_{ji}.$$

정리 7.1에서 $T^\vee w^j=\sum_i a_{ji}v^i$이다. 따라서 표현행렬의 $(i,j)$번째 성분은 $a_{ji}$이며, 이는 $A^T$의 성분이다. $\square$

**예제 7.3.** $T:\mathbb R^3\to\mathbb R^2$, $T(x,y,z)=(x+y,z)$이고 $g(a,b)=2a-3b$라 하자. $T^\vee(g)(x,y,z)=2x+2y-3z$이다. 표준쌍대기저 좌표에서

$$A=\begin{pmatrix}1&1&0\\0&0&1\end{pmatrix},\quad [g]=(2,-3)^T,\quad A^T[g]=(2,2,-3)^T.$$

직접 합성한 범함수와 동일하다.

### 7.4. 소멸자 (annihilator)와 쌍대성

**정의 7.4.** $U\le V$의 소멸자는

$$U^\circ=\{f\in V^\vee:f(u)=0\ \forall u\in U\}$$

이다. 이 공간의 원소는 $U$의 모든 벡터를 0으로 보내는 범함수다. $f,g\in U^\circ$이면 $(af+bg)(u)=0$이므로 부분공간이다.

**정리 7.3.** $\dim V=n$, $\dim U=k$이면 $\dim U^\circ=n-k$이다.

**증명.** $U$의 기저 $(v_1,\ldots,v_k)$를 $V$의 기저 $(v_1,\ldots,v_n)$로 확장한다. 임의의 범함수는 $f=\sum_{i=1}^n f(v_i)v^i$이다. $f\in U^\circ$인 것은 $i\le k$에 대해 $f(v_i)=0$이라는 것과 동치다. 따라서 $U^\circ=\text{span}(v^{k+1},\ldots,v^n)$이다. 이 목록은 쌍대기저의 일부이므로 독립이며 차원은 $n-k$이다. $\square$

**정리 7.4.** 선형사상 $T:V\to W$에 대해

$$\boxed{\ker T^\vee=(\text{im}T)^\circ,\qquad\text{im}T^\vee=(\ker T)^\circ.}$$

**증명.** $g\in\ker T^\vee\iff g\circ T=0\iff g(Tv)=0\ (\forall v\in V)$, 즉 $g\in(\text{im}T)^\circ$이다.

두 번째 등식의 포함관계부터 증명한다. $f=T^\vee g=g\circ T$이면 $v\in\ker T$에 대해 $f(v)=g(0)=0$이므로 $\text{im}T^\vee\subseteq(\ker T)^\circ$이다. 반대로 $f\in(\ker T)^\circ$라 하자. $\text{im}T$에서 $g_0(Tv)=f(v)$로 정의한다. $Tv=Tu$이면 $v-u\in\ker T$이므로 $f(v)=f(u)$이며 $g_0$는 잘 정의된다. $g_0$의 선형성은 $T$와 $f$의 선형성으로부터 성립한다. 이제 상의 기저를 $W$의 기저로 확장하고 추가된 기저벡터에서 $g$의 값을 0으로 정하면 $g_0$를 $W$의 선형범함수 $g$로 확장할 수 있다. 그러면 모든 $v$에 대해 $T^\vee g(v)=g(Tv)=f(v)$이다. 따라서 역포함도 성립한다. $\square$

이에 따라 $r(T^\vee)=\dim V-\dim\ker T=r(T)$이다. 또한

$$T\text{ 단사}\iff T^\vee\text{ 전사},\qquad T\text{ 전사}\iff T^\vee\text{ 단사}.$$

예를 들어 첫 번째는 $\dim\text{im}T^\vee=\dim V^\vee$인 것과 $r(T)=\dim V$인 것이 동치이므로 성립한다. 두 번째도 차원정리로 확인된다. $[T^\vee]=A^T$이므로 이 결과는 행계수와 열계수가 같은 이유를 쌍대성으로 설명하는 별도의 증명이 된다.

**예제 7.4.** $U=\text{span}((1,1,0))\le\mathbb R^3$이다. $f(x,y,z)=ax+by+cz$가 $U^\circ$에 속하려면 $a+b=0$이어야 한다. 따라서

$$U^\circ=\text{span}(f_1,f_2),\qquad f_1(x,y,z)=x-y,\quad f_2(x,y,z)=z.$$

차원은 $3-1=2$이다. 소멸자는 원래 공간의 벡터 집합이 아니라 범함수 집합이다.

### 7.5. 쌍대사상과 수반사상의 차이

일반적인 쌍대공간은 내적을 요구하지 않는다. 쌍대사상의 행렬은 대응하는 쌍대기저에서 $A^T$이다. 반면 내적공간에서 **수반사상(adjoint)** $T^*:W\to V$는

$$\langle Tv,w\rangle_W=\langle v,T^*w\rangle_V$$

를 만족하는 사상이다. 유한차원 표준 복소내적과 표준기저에서 $T(x)=Ax$이면

$$\langle Ax,y\rangle=x^*A^*y=\langle x,A^*y\rangle$$

이므로 수반의 행렬은 $A^*$이다. 일반 정규직교기저에서도 마찬가지다. 비직교기저에서는 내적을 나타내는 Gram 행렬이 추가로 관여한다(04장).

| 개념 | 정의역·공역 | 요구 구조 | 표준 표현 |
|---|---|---|---|
| 쌍대사상 | $W^\vee\to V^\vee$ | 벡터공간 | $A^T$ (대응 쌍대기저) |
| 수반사상 | $W\to V$ | 내적공간 | $A^*$ (정규직교기저) |

표준내적의 경우 벡터 $u$는 범함수 $f_u(v)=u^*v$를 정의한다. 모든 범함수 $f(v)=c^Tv$는 $u=\bar c$를 선택해 이 형태로 표현된다. 실수에서 이 대응은 선형이지만 복소수에서는 $f_{au}=\bar a f_u$이므로 켤레선형이다. 이것이 복소수에서 소멸자, 직교여공간, 쌍대사상, 수반사상을 단순히 동일시해서는 안 되는 이유다.

### 7.6. 이중쌍대공간과 자연동형

유한차원에서 $V$와 $V^\vee$는 차원이 같지만, 두 공간의 특정 동형을 정하려면 기저나 내적 등의 선택이 필요하다. 반면 $V$와 이중쌍대공간 $(V^\vee)^\vee$ 사이에는 별도의 기저 선택 없이 정의되는 자연스러운 동형이 있다.

**정리 7.5.** $J:V\to(V^\vee)^\vee$를 $J(v)(f)=f(v)$로 정의하면 유한차원에서 $J$는 동형이다.

**증명.** 고정된 $v$에 대해 $(af+bg)(v)=af(v)+bg(v)$이므로 $J(v)$는 $V^\vee$ 위의 선형범함수다. 또 모든 $f$에 대해 $J(av+bu)(f)=f(av+bu)=aJ(v)(f)+bJ(u)(f)$이므로 $J$는 선형이다. $J(v)=0$이면 모든 범함수가 $v$에서 0이다. 임의의 기저에 대한 쌍대기저에 적용하면 $v$의 모든 좌표가 0이므로 $v=0$이다. 따라서 단사이고 $\dim(V^\vee)^\vee=\dim V$이므로 전사다. $\square$

몫공간과 소멸자도 연결된다. 자연사영 $\pi:V\to V/U$의 쌍대사상은 $\pi^\vee:(V/U)^\vee\to V^\vee$이다. $\pi$는 전사이므로 $\pi^\vee$는 단사이고, 정리 7.4에 의해 그 상은 $(\ker\pi)^\circ=U^\circ$이다. 따라서 $(V/U)^\vee\cong U^\circ$이다. 즉 $U$의 차이를 무시하는 몫공간에서 정의한 범함수는 원래 공간에서 $U$ 전체를 소멸시키는 범함수에 대응한다.

## 8. 계수 표준형과 계수분해

### 8.1. 계수(rank)가 의미하는 것

$A\in F^{m\times n}$의 계수는 열공간의 차원으로 정의하였다. 정리 6.2에 따라 행공간 차원, 피벗 개수와 일치한다. 따라서 $0\le r(A)\le\min(m,n)$이며, $r(A)=0\iff A=0$이다. 계수는 행렬의 모든 정보가 아니라 독립적으로 전달할 수 있는 방향의 개수를 나타낸다.

### 8.2. 계수 표준형 (rank normal form)

**정리 8.1.** $A\in F^{m\times n}$의 계수가 $r$이면 가역행렬 $P\in F^{m\times m}$와 $Q\in F^{n\times n}$가 존재하여

$$\boxed{PAQ=J_r:=\begin{pmatrix}I_r&0_{r\times(n-r)}\\0_{(m-r)\times r}&0_{(m-r)\times(n-r)}\end{pmatrix}.}$$

**증명 (기저 선택).** $T_A(x)=Ax$로 두자. 핵의 기저 $(k_1,\ldots,k_{n-r})$를 확장하여 정의역의 새 기저를

$$B'=(v_1,\ldots,v_r,k_1,\ldots,k_{n-r})$$

로 정렬한다. 차원정리의 직접 증명에서 $(Av_1,\ldots,Av_r)$는 열공간의 기저다. 이를 공역 기저

$$C'=(Av_1,\ldots,Av_r,w_{r+1},\ldots,w_m)$$

로 확장한다. 새 입력 기저의 표준좌표를 열로 갖는 행렬이 $Q$이고, 새 출력 기저의 표준좌표를 열로 갖는 행렬을 $S$라 하면 $P=S^{-1}$이다. 새 기저에서 처음 $r$개 입력은 출력 표준좌표의 첫 $r$개 단위벡터로 보내지고 나머지는 0으로 보내진다. 따라서 $PAQ=J_r$이다. $\square$

**소거법에 의한 구성.** RREF $R=EA$에서 열 순서를 바꾸어 피벗 열을 모두 왼쪽에 놓는 순열행렬 $Q_0$를 선택하면

$$RQ_0=\begin{pmatrix}I_r&D\\0&0\end{pmatrix}.$$

오른쪽에서 가역행렬 $Q_1=\begin{pmatrix}I_r&-D\\0&I_{n-r}\end{pmatrix}$를 곱하면 $RQ_0Q_1=J_r$이다. 따라서 $P=E$, $Q=Q_0Q_1$로 구성할 수도 있다. $r=0$이거나 남은 행·열이 없는 경우에도 빈 블록 규약으로 성립한다.

**예제 8.1.** $A=\begin{pmatrix}1&2&3\\2&4&6\end{pmatrix}$에 대해 $r=1$, $P=\begin{pmatrix}1&0\\-2&1\end{pmatrix}$라 하면

$$PA=\begin{pmatrix}1&2&3\\0&0&0\end{pmatrix}.$$

$Q=\begin{pmatrix}1&-2&-3\\0&1&0\\0&0&1\end{pmatrix}$를 곱하면 $PAQ=\begin{pmatrix}1&0&0\\0&0&0\end{pmatrix}$이다. 입력의 두 방향은 핵으로 사라지고 한 방향만 출력에 남는다는 구조를 나타낸다.

**따름정리 8.1.** 같은 크기의 두 행렬이 행렬 동치일 필요충분조건은 계수가 같은 것이다.

**증명.** 가역행렬의 왼쪽 곱셈은 열공간을 동형으로 보내고 오른쪽 곱셈은 정의역 전체를 재배열하여 열공간을 바꾸지 않는다. 따라서 행렬 동치이면 계수가 같다. 반대로 계수가 같으면 둘 다 동일한 $J_r$로 변환되므로 서로도 가역 행·열변환으로 연결된다. $\square$

이는 닮음과 다르다. 예를 들어 $I_2$와 $2I_2$는 실수에서 계수 2로 같으므로 행렬 동치이지만 어떤 가역 $P$에 대해서도 $P^{-1}I_2P=I_2$이므로 닮음이 아니다. (우변이 $2I_2$가 안되니까 닮음이 아니라는 말)

### 8.3. 계수분해 (rank factorization)

**정리 8.2.** $A\in F^{m\times n}$의 계수가 $r$이면

$$\boxed{A=CR,\quad C\in F^{m\times r},\ R\in F^{r\times n},\quad r(C)=r(R)=r}$$

인 분해가 존재한다. $C$는 최대 열계수이고 $R$은 최대 행계수다.

**증명.** $A$의 열공간 기저를 원래 행렬의 독립 열 $a_{p_1},\ldots,a_{p_r}$에서 선택하고 $C=[a_{p_1}\ \cdots\ a_{p_r}]$라 두자. 모든 열 $a_j$는 유일하게 $a_j=Cc_j$로 표현된다. $R=[c_1\ \cdots\ c_n]$으로 두면 $A=CR$이다. $C$의 열들은 독립이므로 $r(C)=r$이다. 특히 피벗 인덱스 $p_i$에서 $c_{p_i}=e_i$이다. 따라서 $R$의 열공간은 $F^r$ 전체이며 $r(R)=r$이다. $\square$

**계산법.** $A$의 RREF를 $H$라 하면 $C$는 원래 $A$의 피벗 열이고 $R$은 $H$의 비영행들로 구성하면 된다. $H=EA$의 피벗 열은 처음 $r$개 표준기저이므로 각 다른 열의 위쪽 $r$개 성분이 정확히 해당 열의 기저계수다.

**예제 8.2.**

$$A=\begin{pmatrix}1&2&0&3\\2&4&1&7\\3&6&1&10\end{pmatrix},\quad H=\begin{pmatrix}1&2&0&3\\0&0&1&1\\0&0&0&0\end{pmatrix}.$$

피벗 열은 1,3열이다. 따라서

$$C=\begin{pmatrix}1&0\\2&1\\3&1\end{pmatrix},\quad R=\begin{pmatrix}1&2&0&3\\0&0&1&1\end{pmatrix},\quad CR=A.$$

두 번째 열은 첫 번째 기저 열의 2배이고 네 번째 열은 첫 번째 기저 열의 3배에 세 번째 열을 더한 것이다. $r=2$이며 두 방향의 좌표만으로 전체 행렬을 표현한다.

계수분해는 일반적으로 유일하지 않다. 가역 $S\in F^{r\times r}$에 대해 $A=(CS)(S^{-1}R)$도 동일한 계수분해다. 반대로 두 최대계수 분해 $A=CR=C'R'$가 있다면 $R,R'$이 전사이므로 $\text{im}A=\text{im}C=\text{im}C'$이다. 따라서 두 $C,C'$의 열은 같은 열공간의 기저이고 $C'=CS$인 가역 $S$가 존재한다. $C(R-SR')=0$에서 각 열에 $C$의 단사성을 적용하여 $R'=S^{-1}R$을 얻는다.

### 8.4. 계수 1 행렬과 외적 행렬

비영벡터 $u\in F^m,v\in F^n$에 대해 $uv^T$는 계수 1이다. 각 열이 $v_j u$이며 적어도 한 $v_j\ne0$이므로 열공간이 $\text{span}(u)$다. 복소 내적을 사용할 때는 $uv^*$도 같은 방식으로 계수가 1이다. 정사각인 경우

$$(uv^*)^2=u(v^*u)v^*=(v^*u)uv^*.$$

이는 00장의 3차원 가위곱과 다른 연산인 바깥곱(outer product)이다. $uv^T$는 $x$를 $u(v^Tx)$로 보내므로 입력 벡터에서 스칼라 성분 하나를 추출해 $u$ 방향으로 출력한다. 계수 1인 사상이 독립적인 정보 한 방향만 전달하는 이유다.

**정리 8.3.** 계수 $r$인 행렬은 $r$개의 계수 1 행렬의 합으로 표현할 수 있고, $r$개 미만으로는 표현할 수 없다. $r=0$일 때에는 빈 합이다.

**증명.** 계수분해 $A=CR$에서 $C$의 열을 $c_i$, $R$의 행을 $d_i^T$라 하면 $A=\sum_{i=1}^r c_id_i^T$이다. 최대계수 조건에 의해 모든 $c_i,d_i$가 비영이므로 각 항의 계수는 1이다. 반대로 $A=\sum_{i=1}^k u_iv_i^T$라면 모든 열은 $\text{span}(u_1,\ldots,u_k)$에 속하여 $r(A)\le k$이다. $\square$

계수분해는 정확한 대수적 분해다. 근사적으로 낮은 계수를 갖도록 표현하거나 수치적으로 안정적인 직교 인수를 구하는 SVD는 06장에서 별도로 다룬다.

## 9. 계수의 연산 법칙과 부등식
TODO: 행/렬 공간과 rank, 그리고 그 기저 찾는 방법, 관련 Thm.들 스스로 설명하기

### 9.1. 가역행렬에 의한 계수 보존

**정리 9.1.** $A\in F^{m\times n}$, 가역 $P\in F^{m\times m}$, $Q\in F^{n\times n}$에 대해

$$r(PA)=r(AQ)=r(PAQ)=r(A).$$

**증명.** $\text{im}(PA)=P(\text{im}A)$이고 $P$는 동형이므로 차원이 같다. $Q$는 전사이므로 $\text{im}(AQ)=\{A(Qx):x\in F^n\}=\text{im}A$이다. 두 결과를 반복 적용한다. $\square$

왼쪽 가역행렬의 곱은 열공간 자체를 바꿀 수 있지만 계수는 보존한다. 오른쪽 가역행렬의 곱은 열공간 자체를 보존한다. 반대로 행공간 관점에서는 왼쪽 가역행렬의 곱이 행공간을 보존한다.

### 9.2. 행렬곱의 계수 — 정확식과 상계·하계

$A\in F^{m\times n}$, $B\in F^{n\times p}$라 하자. $AB$의 치역은

$$\text{im}(AB)=A(\text{im}B)\subseteq\text{im}A.$$

즉 $B$가 보낸 출력 중 $A$의 핵에 속하는 방향은 두 번째 사상에서 사라진다.

**정리 9.2 (곱의 계수 정확식).**

$$\boxed{r(AB)=r(B)-\dim(\text{im}B\cap\ker A).}$$

**증명.** $U=\text{im}B$ 위의 제한사상 $A|_U:U\to F^m$을 생각한다. 핵은 $U\cap\ker A$이고 상은 $A(U)=\text{im}(AB)$이다. 차원정리를 적용하면 $\dim U=\dim(U\cap\ker A)+r(AB)$이다. $\dim U=r(B)$를 대입한다. $\square$

대수적 행공간에서도 $\text{Row}_{\mathrm{alg}}(AB)=\text{im}(B^TA^T)\subseteq\text{im}B^T=\text{Row}_{\mathrm{alg}}(B)$이다. 즉 곱의 열공간은 왼쪽 인수의 열공간에, 행공간은 오른쪽 인수의 행공간에 포함된다.

**따름정리 9.1.**

$$\boxed{\max\{0,r(A)+r(B)-n\}\le r(AB)\le\min\{r(A),r(B)\}.}$$

**증명.** 상의 포함관계로 $r(AB)\le r(A)$이고, 정확식에서 빼는 항이 음이 아니므로 $r(AB)\le r(B)$이다. 또한 $\dim(\text{im}B\cap\ker A)\le\dim\ker A=n-r(A)$이므로

$$r(AB)\ge r(B)-(n-r(A))=r(A)+r(B)-n.$$

계수는 음이 아닌 정수이므로 하계에 0도 포함한다. $\square$

이 하계가 Sylvester 계수부등식이다. $n$은 두 행렬의 공통 내측 차원이다. 일반적으로 $r(AB)=r(A)r(B)$라는 식은 성립하지 않는다.

**예제 9.1.**

$$A=\begin{pmatrix}1&0&0\\0&1&0\end{pmatrix},\quad B=\begin{pmatrix}1&0\\0&0\\0&1\end{pmatrix}.$$

$r(A)=r(B)=2$, 내측 차원 $n=3$이다. $\text{im}B=\text{span}(e_1,e_3)$, $\ker A=\text{span}(e_3)$이므로 교집합 차원은 1이다. 따라서 $r(AB)=2-1=1$이다. 직접 곱하면 $AB=\begin{pmatrix}1&0\\0&0\end{pmatrix}$로 확인된다. Sylvester 하계 $2+2-3=1$에 등호가 성립한다.

**따름정리 9.2 (계수 보존의 정확한 조건).**

$$r(AB)=r(B)\iff\text{im}B\cap\ker A=\{0\},$$

$$r(AB)=r(A)\iff\text{im}B+\ker A=F^n.$$

첫 번째는 정확식에서 직접 성립한다. 두 번째는 $A(\text{im}B)=A(F^n)$일 필요충분조건이 모든 $x\in F^n$에 대해 $Ax=Ab$인 $b\in\text{im}B$가 존재하는 것, 즉 $x-b\in\ker A$인 것임을 이용한다. 특히 $A$가 최대 열계수이면 핵이 0이므로 $r(AB)=r(B)$이며, $B$가 최대 행계수이면 $\text{im}B=F^n$이므로 $r(AB)=r(A)$이다. 가역 정사각행렬 조건보다 일반적인 결과다.

### 9.3. Frobenius 계수부등식

**정리 9.3.** $A\in F^{m\times n}$, $B\in F^{n\times p}$, $C\in F^{p\times q}$이면

$$\boxed{r(AB)+r(BC)\le r(B)+r(ABC).}$$

**증명.** $U=\text{im}(BC)$, $W=\text{im}B$이면 $U\subseteq W$이다. 따라서 $U\cap\ker A\subseteq W\cap\ker A$이다. 정리 9.2를 적용하면

$$\begin{aligned}r(BC)-r(ABC)&=\dim(U\cap\ker A)\\&\le\dim(W\cap\ker A)=r(B)-r(AB).\end{aligned}$$

항을 정리하면 원하는 부등식이 얻어진다. $\square$

$B=I_n$으로 선택하면 $r(A)+r(C)\le n+r(AC)$이므로 Sylvester 부등식이 특수한 경우로 나온다.

### 9.4. 합과 차의 계수

**정리 9.4.** 같은 크기의 두 행렬 $A,B$에 대해

$$\boxed{|r(A)-r(B)|\le r(A+B)\le r(A)+r(B).}$$

**증명.** 임의의 $x$에서 $(A+B)x=Ax+Bx$이므로 $\text{im}(A+B)\subseteq\text{im}A+\text{im}B$이다. 부분공간의 차원 공식으로 상계를 얻는다. $A=(A+B)-B$에 상계를 적용하면 $r(A)\le r(A+B)+r(B)$이고, $B=(A+B)-A$에도 적용하면 $r(B)\le r(A+B)+r(A)$이다. 이를 합치면 하계를 얻는다. $\square$

**정리 9.5 (합의 계수에 대한 등호 조건).** $A,B\in F^{m\times n}$에 대해

$$r(A+B)=r(A)+r(B)$$

일 필요충분조건은

$$\text{im}A\cap\text{im}B=\{0\},\qquad\text{im}A^T\cap\text{im}B^T=\{0\}$$

가 동시에 성립하는 것이다.

**증명.** 필요성: $r(A+B)\le\dim(\text{im}A+\text{im}B)=r(A)+r(B)-\dim(\text{im}A\cap\text{im}B)$이다. 가정한 등호가 성립하려면 마지막 교집합 차원이 0이어야 한다. 전치행렬 $A^T,B^T$에 같은 논리를 적용하고 $r(A^T)=r(A)$를 이용하면 두 번째 조건도 얻는다.

충분성: $H=\begin{pmatrix}A\\B\end{pmatrix}$를 정의한다. 행공간은 두 행공간의 합이므로 두 번째 조건에 의해 $r(H)=r(A)+r(B)$이다. 한편 첫 번째 조건으로 $(A+B)x=0\iff Ax=-Bx\in\text{im}A\cap\text{im}B\iff Ax=Bx=0$이다. 따라서 $\ker(A+B)=\ker H$이다. 두 행렬의 정의역 차원이 $n$으로 같으므로 차원정리에서 $r(A+B)=r(H)=r(A)+r(B)$이다. $\square$

**예제 9.2.** 열벡터 $A=(1,0)^T$, $B=(0,1)^T$의 열공간은 직교하여 교집합이 0이다. 하지만 두 행공간은 모두 $\mathbb R$이므로 교집합이 0이 아니다. $r(A+B)=1$, $r(A)+r(B)=2$이다. 열공간의 직교성만으로 합의 계수가 더해지지 않는다.

반면 같은 크기의 자기수반행렬 $A^*=A$, $B^*=B$에서 열공간이 직교하면 $A^*B=0$이므로 $AB=0$ 및 $BA=0$이다. 또 복소수에서는 $\text{im}A^T=\overline{\text{im}A}$, $\text{im}B^T=\overline{\text{im}B}$이므로 행공간의 교집합도 0이다. 따라서 정리 9.5에 의해 $r(A+B)=r(A)+r(B)$이다.

### 9.5. 수평·수직 결합의 계수

**정리 9.6.** $A,B$의 행 수가 동일하면

$$\boxed{r([A\ B])=r(A)+r(B)-\dim(\text{im}A\cap\text{im}B).}$$

**증명.** $[A\ B](x,y)^T=Ax+By$이므로 $\text{im}([A\ B])=\text{im}A+\text{im}B$이다. 01장의 부분공간 합의 차원 공식으로 결론을 얻는다. $\square$

열 수가 같은 $A,B$에 대해서는 전치하여 같은 논리를 적용하면

$$r\begin{pmatrix}A\\B\end{pmatrix}=r(A)+r(B)-\dim(\text{im}A^T\cap\text{im}B^T)$$

이다. $A,B$의 열공간이 직교할 필요충분조건은 $A^*B=0$이다. 실제로 모든 $x,y$에 대해 $\langle Ax,By\rangle=x^*A^*By=0$인 것과 동치다. 직교하면 수평 결합의 계수는 더해진다. 수평 결합 $[A\ B]$, 수직 결합, 원소별 합 $A+B$, 일반 곱 $AB$는 다른 연산임을 명확히 구별한다.

### 9.6. 블록 대각행렬과 Kronecker 곱

직사각행렬에도 블록 대각 결합 $A\oplus B=\begin{pmatrix}A&0\\0&B\end{pmatrix}$를 정의할 수 있다. 치역은 서로 다른 좌표영역에 놓인 열공간의 외부 직합이므로

$$\boxed{r(A\oplus B)=r(A)+r(B).}$$

Kronecker 곱은 03장의 정의와 성분별 곱셈 법칙을 사용한다. $A\otimes B$는 블록 $(i,j)$가 $a_{ij}B$인 행렬이다.

**정리 9.7.** $\boxed{r(A\otimes B)=r(A)r(B).}$

**증명.** $PAQ=J_r$, $UBV=J_s$인 계수 표준형을 취한다. Kronecker 곱의 곱셈 법칙에 의해

$$(P\otimes U)(A\otimes B)(Q\otimes V)=J_r\otimes J_s.$$

양쪽의 곱셈 행렬은 가역이다. 예를 들어 $(P\otimes U)^{-1}=P^{-1}\otimes U^{-1}$이다. $J_r\otimes J_s$의 비영 열은 서로 다른 $rs$개의 표준기저벡터이고 나머지는 0이다. 따라서 계수는 $rs$이며 가역곱에 의해 원래 계수와 같다. $\square$

### 9.7. 최대계수와 가역성 동치조건

$m\times n$ 행렬에서 $r(A)=n$이면 최대 열계수(full column rank), $r(A)=m$이면 최대 행계수(full row rank)라 한다. $r(A)=\min(m,n)$을 최대계수(full rank)라고도 한다.

| 조건 | 최대 열계수 | 최대 행계수 |
|---|---|---|
| 차원 조건 | $n\le m$ | $m\le n$ |
| 사상 | 단사 | 전사 |
| 핵 / 상 | $\ker A=\{0\}$, $\text{im}A=F^n$ | $\text{im}A=F^m$, $\ker A^*=\{0\}$ |
| 역행렬 조건 | 왼쪽 역 존재 | 오른쪽 역 존재 |
| 실수·복소수 Gram 행렬 | $A^*A$ 가역 | $AA^*$ 가역 |

정사각행렬에서는 최대 열계수와 최대 행계수 모두 $r(A)=n$이다. 여기에 가역성, RREF가 $I_n$인 조건, 모든 우변에 대해 유일해가 있는 조건이 동치다. 03장에서는 행렬식이 0이 아닌 조건도 동치임을 증명한다.

### 9.8. 멱등행렬의 계수

$P^2=P$이면 01장의 직합과 대수적 사영 이론에 의해

$$F^n=\text{im}P\oplus\ker P,\qquad\text{im}(I-P)=\ker P.$$

따라서

$$\boxed{r(I-P)=n-r(P).}$$

이 결과에는 대칭성이나 직교사영 조건이 필요하지 않다. 또한 두 직합 공간의 기저를 이어 붙이면 $P$의 행렬은 $\text{diag}(I_r,0)$이 된다. 따라서 $F=\mathbb R,\mathbb C$에서는 $\text{tr}P=r(P)$이다(대각합의 닮음 불변성은 03장). 단순히 고윳값이 0 또는 1이라는 사실만으로 계수와 대각합이 같다고 주장하는 대신 직합 분해로 근거를 제공한다.

## 10. Gram 행렬과 정규방정식의 가해성

이 절은 실수 또는 복소수의 표준 내적을 가정한다. 양정치성, 정사영 및 최소제곱 최적화 자체의 일반 이론은 04, 06, 08장에서 전개한다. 여기서는 계수 및 해의 존재성에 초점을 맞춘다.

Gram 행렬은 $A^*A$와 $AA^*$ 이다.

### 10.1. Gram 행렬의 핵, 상과 계수

**정리 10.1.** $A\in F^{m\times n}$ ($F=\mathbb R,\mathbb C$)에 대해

$$\boxed{\ker(A^*A)=\ker A,\qquad\ker(AA^*)=\ker A^*.}$$

**증명.** $Ax=0$이면 $A^*Ax=0$이다. 반대로 $A^*Ax=0$이면

$$0=x^*A^*Ax=(Ax)^*(Ax)=\sum_{i=1}^m|(Ax)_i|^2.$$

모든 항이 음이 아니므로 $Ax=0$이다. 따라서 두 핵이 같다. $A^*$에 대해 같은 결과를 적용하면 두 번째 식이 성립한다. $\square$

동일한 정의역 차원에 차원정리를 적용하면

$$\boxed{r(A^*A)=r(AA^*)=r(A^*)=r(A).}$$

또 $\text{im}(A^*A)\subseteq\text{im}A^*$이고 차원이 동일하므로

$$\boxed{\text{im}(A^*A)=\text{im}A^*,\qquad\text{im}(AA^*)=\text{im}A.}$$

**따름정리.** $A^*A$가 가역일 필요충분조건은 $A$가 단사(최대 열계수)인 것이다. $AA^*$가 가역일 필요충분조건은 $A$가 전사(최대 행계수)인 것이다. 두 Gram 행렬의 계수는 같지만 크기는 $n\times n$과 $m\times m$으로 다르므로 가역성은 다를 수 있다.

**반례 10.1 (복소수에서 전치만 취하는 경우).** $A=(1,i)^T\in\mathbb C^{2\times1}$이면 $r(A)=1$이지만 $A^TA=1+i^2=0$이라 계수가 0이다. 반면 $A^*A=2$이다. 복소수에서는 켤레전치를 사용해야 한다. 또한 일반 체에서는 제곱합이 0이라는 사실이 각각의 성분이 0임을 보장하지 않으므로 이 정리를 그대로 적용하지 않는다.

**예제 10.1.** $A=\begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix}$이면

$$A^TA=\begin{pmatrix}2&1\\1&2\end{pmatrix},\qquad AA^T=\begin{pmatrix}1&0&1\\0&1&1\\1&1&2\end{pmatrix}.$$

두 행렬의 계수는 2이다. $A^TA$는 $2\times2$ 최대계수이므로 가역이지만 $AA^T$는 $3\times3$ 특이행렬이다.

### 10.2. Gram 형태의 등식에서 원래 행렬의 등식으로

**정리 10.2.** 곱이 정의되는 크기의 행렬 $P,Q,X$에 대해

$$PXX^*=QXX^*\iff PX=QX.$$

**증명.** 역방향은 양변 오른쪽에 $X^*$를 곱하면 된다. 정방향은 $D=P-Q$라 놓으면 $DXX^*=0$이다. 오른쪽에 $D^*$를 곱하면 $(DX)(DX)^*=0$이다. 정리 10.1에서 $r(DX)=r((DX)(DX)^*)=0$이므로 $DX=0$, 즉 $PX=QX$이다. $\square$

### 10.3. 정규방정식이 항상 해를 갖는 이유

$X\in F^{n\times p}$, $y\in F^n$인 최소제곱 문제에서 등장하는 정규방정식(normal equations)은

$$X^*X\beta=X^*y$$

이다. 이 방정식은 $X^*X$가 특이하더라도 항상 가해이다.

**정리 10.3.** 모든 $y\in F^n$에 대해 정규방정식의 해 $\beta\in F^p$가 존재한다. 해가 유일할 필요충분조건은 $r(X)=p$이다.

**증명 1 (열공간).** 정리 10.1에서 $\text{im}(X^*X)=\text{im}X^*$이다. $X^*y\in\text{im}X^*$이므로 $X^*y\in\text{im}(X^*X)$이다. 가해성 정리에서 해가 존재한다. 핵이 $\ker X$와 같으므로 해의 유일성은 $\ker X=0$, 즉 $r(X)=p$와 동치다. $\square$

**증명 2 (확대행렬의 계수).**

$$\begin{aligned}r(X^*)&=r(X^*X)\\&\le r([X^*X\mid X^*y])\\&=r(X^*[X\mid y])\\&\le r(X^*).\end{aligned}$$

첫 등식은 Gram 행렬의 계수 등식, 첫 부등식은 열 추가가 계수를 줄이지 않는다는 사실, 마지막 부등식은 곱의 계수 상계에 의한 것이다. 양 끝이 같으므로 $r(X^*X)=r([X^*X\mid X^*y])$이다. 따라서 가해성 정리를 적용하여 해의 존재를 얻는다. $\square$

**예제 10.2 (열종속인 설계행렬).**

$$X=\begin{pmatrix}1&2\\2&4\\3&6\end{pmatrix},\quad y=(1,0,2)^T.$$

두 번째 열은 첫 번째 열의 2배이므로 $r(X)=1$이다. 직접 계산하면

$$X^TX=\begin{pmatrix}14&28\\28&56\end{pmatrix},\qquad X^Ty=(7,14)^T.$$

정규방정식은 $14\beta_1+28\beta_2=7$과 그 2배인 식이다. 따라서

$$\beta_1+2\beta_2=\frac12,\qquad \beta=(1/2-2t,t)^T\quad(t\in\mathbb R).$$

해가 존재하지만 유일하지 않다. 그럼에도 모든 해에서

$$X\beta=(\beta_1+2\beta_2)(1,2,3)^T=(1/2,1,3/2)^T$$

로 동일하다. 일반적으로 두 정규방정식의 해 $\beta_1,\beta_2$의 차는 $\ker(X^*X)=\ker X$에 속하므로 $X\beta_1=X\beta_2$이다. 이는 회귀에서 계수벡터의 식별성과 적합값의 유일성을 구별해야 하는 이유이며, 최소제곱과 정사영의 관계는 04장 및 08장에서 다룬다.

## 11. 기본 결과의 연결

다음 등식들은 서로 다른 정의 또는 계산 방법에서 출발하지만 동일한 값인 계수를 제공한다.

$$\begin{aligned}
r(A)&=\dim\text{im}A=\dim\text{im}A^T\\
&=\text{RREF의 피벗 개수}\\
&=n-\dim\ker A\\
&=\text{계수분해의 최소 내측 차원}.
\end{aligned}$$

실수·복소수에서는 $r(A^*)$, $r(A^*A)$, $r(AA^*)$도 동일하다. 06장의 특잇값 분해에서는 0이 아닌 특잇값의 개수와도 같음을 증명한다. 이 장의 계수 정리는 그 증명에 앞서 성립하므로 SVD나 고윳값의 성질을 가정하지 않는다.

최소 내측 차원의 등식은 다음과 같이 확인한다. $A=BC$에서 $B\in F^{m\times k}$, $C\in F^{k\times n}$이면 곱의 계수 상계로 $r(A)\le\min(r(B),r(C))\le k$이다. 8절의 계수분해에서는 실제로 $k=r(A)$가 가능하므로 최소값이 정확히 $r(A)$이다.

## 12. 연습문제

$P_n=\mathbb R[t]_{\le n}$이라 한다.

**1.** 두 행렬의 열공간이 동일하면 계수가 동일함을 증명하고 역이 성립하지 않는 반례를 제시하라.

**2.** $A\in\mathbb R^{m\times n}$에 대해 $A^TA$의 가역성과 $A$의 단사성이 동치임을 증명하라.

**3.** $L:P_n\to P_{n+1}$을 $L(p)=tp$로 정의할 때 선형임을 증명하고 핵과 상 및 그 차원을 구하라.

**4.** $P_3\to\mathbb R^4$, $M_{2\times2}(\mathbb R)\to\mathbb R^4$인 좌표사상을 구체적으로 정의하고 각각 동형임을 증명하라.

**5.** 기저 $B=(v_1,v_2,v_3)$에 대한 자기사상의 표현행렬이

$$A=\begin{pmatrix}3&4&7\\-3&4&7\\-3&4&7\end{pmatrix}$$

일 때 새 기저 $B'=(v_1,v_1+v_2,v_1+v_2+v_3)$에서의 표현행렬을 구하라.

**6.** 행렬

$$M=\begin{pmatrix}1&2&0&4&5&-3\\-1&-2&3&-4&5&3\\0&0&3&0&4&1\end{pmatrix}$$

의 RREF와 네 기본 부분공간의 기저를 구하고 차원정리를 검증하라. 계수분해도 구하라.

**7.** 가우스 소거법으로 다음을 풀어라.

$$(1)\ \begin{cases}2x+4y-3z=5\\x+y+2z=6\\3x+2y+4z=9\end{cases}\qquad(2)\ \begin{cases}2x+3y-6z=10\\x+2y+3z=15\end{cases}$$

**8.** $T:\mathbb R^3\to\mathbb R^2$, $T(x,y,z)=(x+z,y+z)$의 핵 및 상을 구하고 선형인 오른쪽 역을 서로 다른 두 가지 방법으로 구성하라.

**9.** $V=P_2$, 기저 $B=(1,t,t^2)$에 대해 선형범함수 $f(p)=p(2)-p'(0)$를 쌍대기저의 선형결합으로 표현하고 핵을 구하라.

**10.** $B=((1,2),(3,1))$인 $\mathbb R^2$의 쌍대기저를 구하라. $f(x,y)=2x-y$를 이 쌍대기저로 표현하라.

**11.** $T:\mathbb R^3\to\mathbb R^2$, $T(x,y,z)=(x+y,y+z)$의 쌍대사상 행렬을 구하고 $\text{im}T^\vee=(\ker T)^\circ$임을 직접 확인하라.

**12.** $A=\begin{pmatrix}2&4&2\\1&2&1\end{pmatrix}$의 계수 표준형 $PAQ=J_1$과 최대계수분해 $A=CR$을 구하라.

**13.** $A=\begin{pmatrix}1&0&0\\0&1&0\end{pmatrix}$일 때 $B_1=\begin{pmatrix}1&0\\0&1\\0&0\end{pmatrix}$, $B_2=\begin{pmatrix}0&0\\1&0\\0&1\end{pmatrix}$ 각각에 대해 $r(AB_j)$를 구하고 정확식과 Sylvester 부등식을 확인하라.

**14.** $A=uv^T$, $B=st^T$에서 $u,s\in F^m$과 $v,t\in F^n$이 모두 비영이라고 하자. $r(A+B)=2$일 필요충분조건을 증명하라.

**15.** $A=(1\ \ i)$에 대해 대수적 행공간과 내적에 대응하는 행공간 및 핵을 구하라. $A^TA$와 $A^*A$의 계수가 이 예에서는 어떻게 되는지 각각 확인하고, 전치에 대해서는 일반적인 Gram 계수 등식이 성립하지 않는 별도 반례를 구성하라.

**16.** $P=\begin{pmatrix}1&2\\0&0\end{pmatrix}$가 멱등인지 확인하고 $\text{im}P$, $\ker P$, $r(I-P)$, $\text{tr}P$를 구하라. 이 사상이 정사영인지도 판단하라.

**17.** $X=\begin{pmatrix}1&1\\2&2\\0&0\end{pmatrix}$, $y=(1,3,5)^T$에 대해 정규방정식의 모든 해 및 공통 적합값을 구하라. 원래 방정식 $X\beta=y$는 가해인지 판단하라.

## 13. 연습문제 상세 풀이

### 문제 1. 같은 계수와 같은 열공간의 구별

$\text{Col}(A)=\text{Col}(B)$이면 양변의 차원이 같으므로 $r(A)=r(B)$이다. 반대로 $A=(1,0)^T$, $B=(0,1)^T$는 모두 계수 1이지만 열공간이 각각 $x$축과 $y$축으로 다르다. 따라서 계수가 같다는 것은 전달할 수 있는 독립적인 방향의 개수가 같다는 뜻이고, 그 방향 자체가 같다는 뜻은 아니다.

### 문제 2. Gram 행렬과 단사성

$A^TAx=0$이면 양변에 $x^T$를 왼쪽에서 곱하여 $\|Ax\|^2=0$을 얻는다. 실수에서는 제곱합이 0이면 각 성분이 0이므로 $Ax=0$이다. 역은 직접 성립한다. 따라서 $\ker(A^TA)=\ker A$이다. $A^TA$는 $n\times n$ 정사각이므로

$$A^TA\text{ 가역}\iff\ker(A^TA)=\{0\}\iff\ker A=\{0\}\iff A\text{ 단사}.$$

증명 완료.

### 문제 3. 다항식에 변수를 곱하는 사상

$L(ap+bq)=t(ap+bq)=a(tp)+b(tq)=aL(p)+bL(q)$이므로 선형이다. $tp=0$인 영다항식이면 계수를 비교하여 $p=0$이다. 따라서 핵은 영공간이다.

임의의 $p=a_0+a_1t+\cdots+a_nt^n$에 대해 $L(p)=a_0t+a_1t^2+\cdots+a_nt^{n+1}$이다. 상은 $\text{span}(t,t^2,\ldots,t^{n+1})$이고 상수항이 0인 다항식 전체다. 단항식 기저의 일부이므로 상 차원은 $n+1$이다. 정의역 차원도 $n+1$이므로 단사이고 공역 차원 $n+2$보다 작아 전사는 아니다.

### 문제 4. 좌표사상의 동형

첫 번째 사상을 $L_1(a+bt+ct^2+dt^3)=(a,b,c,d)^T$로 정한다. 계수별 연산으로 선형이며 $L_1(p)=0$이면 모든 계수가 0이므로 단사다. 모든 $(a,b,c,d)$에 대해 대응하는 다항식이 있으므로 전사다. 역은 $(a,b,c,d)^T\mapsto a+bt+ct^2+dt^3$이다.

두 번째 사상은 행렬단위 순서를 $(E_{11},E_{21},E_{12},E_{22})$로 고정하고

$$L_2\begin{pmatrix}a&b\\c&d\end{pmatrix}=(a,c,b,d)^T$$

로 정한다. 성분별 연산으로 선형이며 영좌표는 영행렬에만 대응하므로 단사다. 임의의 $(w,x,y,z)^T$는 행렬 $\begin{pmatrix}w&y\\x&z\end{pmatrix}$의 좌표이므로 전사다. 두 사상은 각각 동형이다. 따라서 $P_3$와 $M_{2\times2}(\mathbb R)$ 사이에도 $L_2^{-1}\circ L_1$이라는 동형이 존재한다.

### 문제 5. 기저변환

새 기저벡터를 기존 기저로 표현한 행렬과 역은

$$P=\begin{pmatrix}1&1&1\\0&1&1\\0&0&1\end{pmatrix},\qquad P^{-1}=\begin{pmatrix}1&-1&0\\0&1&-1\\0&0&1\end{pmatrix}.$$

이 행렬은 가역이므로 주어진 목록이 실제로 기저임도 확인된다. 먼저

$$AP=\begin{pmatrix}3&7&14\\-3&1&8\\-3&1&8\end{pmatrix}.$$

왼쪽에서 $P^{-1}$을 곱하면

$$\boxed{[T]_{B'\leftarrow B'}=P^{-1}AP=\begin{pmatrix}6&6&6\\0&0&0\\-3&1&8\end{pmatrix}.}$$

첫 열을 직접 검산하면 $T(v_1)=3v_1-3v_2-3v_3=6v_1-3(v_1+v_2+v_3)$이므로 새 좌표는 $(6,0,-3)^T$이다.

### 문제 6. RREF와 계수분해 및 차원정리

$$\begin{aligned}M&=\begin{pmatrix}1&2&0&4&5&-3\\-1&-2&3&-4&5&3\\0&0&3&0&4&1\end{pmatrix}\\
&\xrightarrow{R_2+R_1}\begin{pmatrix}1&2&0&4&5&-3\\0&0&3&0&10&0\\0&0&3&0&4&1\end{pmatrix}\\
&\xrightarrow{R_3-R_2}\begin{pmatrix}1&2&0&4&5&-3\\0&0&3&0&10&0\\0&0&0&0&-6&1\end{pmatrix}\\
&\xrightarrow{R_3/(-6)}\begin{pmatrix}1&2&0&4&5&-3\\0&0&3&0&10&0\\0&0&0&0&1&-1/6\end{pmatrix}\\
&\xrightarrow{R_1-5R_3,\ R_2-10R_3}\begin{pmatrix}1&2&0&4&0&-13/6\\0&0&3&0&0&5/3\\0&0&0&0&1&-1/6\end{pmatrix}\\
&\xrightarrow{R_2/3}H=\begin{pmatrix}1&2&0&4&0&-13/6\\0&0&1&0&0&5/9\\0&0&0&0&1&-1/6\end{pmatrix}.
\end{aligned}$$

피벗 열은 1,3,5열이다. 그러므로 $r(M)=3$이고, 열공간은 $\mathbb R^3$ 전체다. 정리 5.1, 6.1에 근거하여, 열공간의 기저는 원래 $M$의 해당 열들

$$c_1=(1,-1,0)^T,\quad c_2=(0,3,3)^T,\quad c_3=(5,5,4)^T$$

이다. 행공간의 기저는 $H$의 세 비영행을 전치한 것이다. 동차방정식은

$$x_1=-2x_2-4x_4+\frac{13}{6}x_6,\qquad x_3=-\frac59 x_6,\qquad x_5=\frac16x_6$$

이고 $x_2,x_4,x_6$은 자유변수다. 따라서 핵의 기저는

$$\boxed{(-2,1,0,0,0,0)^T,\ (-4,0,0,1,0,0)^T,\ (13/6,0,-5/9,0,1/6,1)^T.}$$

마지막 벡터에 18을 곱해서 $(39,0,-10,0,3,18)^T$로 사용해도 된다. 핵 차원은 3이다. 좌영공간은 $\ker M^T=\{0\}$이므로 기저는 빈 목록이다. 따라서 차원정리는

$$6=r(M)+\dim\ker M=3+3$$

으로 성립한다. 계수분해는

$$M=CH,\qquad C=\begin{pmatrix}1&0&5\\-1&3&5\\0&3&4\end{pmatrix}$$

이다. $C$의 열이 원래 피벗 열이고 $H$의 모든 행이 비영행이므로 두 인수는 각각 최대계수다. 직접 곱하면 원래 $M$을 얻는다.

### 문제 7. 연립방정식

**(1)**

$$\begin{aligned}
\left[\begin{array}{ccc|c}2&4&-3&5\\1&1&2&6\\3&2&4&9\end{array}\right]&\xrightarrow{R_1\leftrightarrow R_2}\left[\begin{array}{ccc|c}1&1&2&6\\2&4&-3&5\\3&2&4&9\end{array}\right]\\
&\xrightarrow{R_2-2R_1,\ R_3-3R_1}\left[\begin{array}{ccc|c}1&1&2&6\\0&2&-7&-7\\0&-1&-2&-9\end{array}\right]\\
&\xrightarrow{R_2\leftrightarrow R_3,\ -R_2}\left[\begin{array}{ccc|c}1&1&2&6\\0&1&2&9\\0&2&-7&-7\end{array}\right]\\
&\xrightarrow{R_3-2R_2}\left[\begin{array}{ccc|c}1&1&2&6\\0&1&2&9\\0&0&-11&-25\end{array}\right].
\end{aligned}$$

뒤에서부터 대입하면 $z=25/11$, $y=9-2z=49/11$, $x=6-y-2z=-3$이다. 세 피벗이 있으므로 유일해다.

**(2)**

$$\left[\begin{array}{ccc|c}2&3&-6&10\\1&2&3&15\end{array}\right]\xrightarrow{R_1\leftrightarrow R_2}\left[\begin{array}{ccc|c}1&2&3&15\\2&3&-6&10\end{array}\right]\xrightarrow{R_2-2R_1}\left[\begin{array}{ccc|c}1&2&3&15\\0&-1&-12&-20\end{array}\right].$$

$z=t$를 자유변수로 두면 $y=20-12t$, $x=-25+21t$이다. 따라서 해집합은

$$\boxed{(-25,20,0)+t(21,-12,1),\qquad t\in\mathbb R.}$$

특수해 하나와 동차해 방향 하나를 더한 아핀직선이다.

### 문제 8. 오른쪽 역의 비유일성

$T(x,y,z)=0$이면 $x=y=-z$이므로 $\ker T=\text{span}((-1,-1,1))$이다. $T(a,b,0)=(a,b)$이므로 전사다. 첫 번째 오른쪽 역은 $R_1(a,b)=(a,b,0)$이다. 두 번째는 $R_2(a,b)=(0,b-a,a)$이다. 두 사상 모두 선형이고

$$T(R_1(a,b))=(a,b),\qquad T(R_2(a,b))=(a,b)$$

이다. 두 오른쪽 역의 차 $R_2-R_1$은 입력 $(a,b)$를 $a(-1,-1,1)$로 보낸다. 항상 핵에 속하므로 출력에서는 차이가 사라진다. 비단사인 전사에서는 오른쪽 역이 일반적으로 유일하지 않음을 보여 준다.

### 문제 9. 다항식 공간의 쌍대기저

$p=a+bt+ct^2$이면 $p(2)=a+2b+4c$, $p'(0)=b$이므로 $f(p)=a+b+4c$이다. 단항식 기저의 쌍대기저 $\phi_0,\phi_1,\phi_2$는 각각 계수 $a,b,c$를 추출한다. 따라서 $f=\phi_0+\phi_1+4\phi_2$이다. 핵에서 $a=-b-4c$이므로

$$p=b(t-1)+c(t^2-4),\qquad\ker f=\text{span}(t-1,t^2-4).$$

두 다항식은 차수가 다르므로 독립이며 핵 차원은 2이다.

### 문제 10. 비표준 쌍대기저

$P=\begin{pmatrix}1&3\\2&1\end{pmatrix}$의 역은 $P^{-1}=\frac1{-5}\begin{pmatrix}1&-3\\-2&1\end{pmatrix}$이다. 이 행렬은 표준좌표를 $B$-좌표로 보내며 각 행이 좌표를 추출하는 범함수다. 따라서

$$b^1(x,y)=\frac{-x+3y}{5},\qquad b^2(x,y)=\frac{2x-y}{5}.$$

$f(b_1)=2-2=0$, $f(b_2)=6-1=5$이므로 $f=5b^2$이다. 실제로 $5b^2(x,y)=2x-y$이다.

### 문제 11. 쌍대사상의 상과 핵의 소멸자

$$A=\begin{pmatrix}1&1&0\\0&1&1\end{pmatrix},\qquad[T^\vee]=A^T=\begin{pmatrix}1&0\\1&1\\0&1\end{pmatrix}.$$

$\ker T$는 $(x,y,z)=(-s,s,-s)$의 형태이므로 $K=\text{span}((-1,1,-1))$이다. 범함수 $f(x,y,z)=ax+by+cz$가 $K^\circ$에 속하려면 $-a+b-c=0$, 즉 $b=a+c$여야 한다. 따라서 해당 범함수의 계수는 $(a,a+c,c)^T$이다. 한편

$$A^T(a,c)^T=(a,a+c,c)^T$$

이므로 이 계수 목록 전체가 정확히 $\text{im}T^\vee$이다. 두 공간의 일치가 직접 확인된다.

### 문제 12. 계수 표준형과 최대계수분해

$$P=\begin{pmatrix}0&1\\1&-2\end{pmatrix}$$

로 두면 첫째·둘째 행의 교환과 배수 제거에 따라

$$PA=\begin{pmatrix}1&2&1\\0&0&0\end{pmatrix}.$$

이제 $Q=\begin{pmatrix}1&-2&-1\\0&1&0\\0&0&1\end{pmatrix}$로 두면

$$PAQ=\begin{pmatrix}1&0&0\\0&0&0\end{pmatrix}=J_1.$$

$P,Q$는 기본 행·열연산의 곱이므로 가역이다. 원래 피벗 열은 $(2,1)^T$이며 RREF의 비영행은 $(1,2,1)$이다. 따라서 $C=(2,1)^T$, $R=(1\ \ 2\ \ 1)$이고 $CR=A$이다. 두 인수 모두 계수 1이다.

### 문제 13. 곱의 계수 정확식

$r(A)=2$, $r(B_1)=r(B_2)=2$이며 $\ker A=\text{span}(e_3)$이다.

$\text{im}B_1=\text{span}(e_1,e_2)$이므로 교집합은 영공간이고 $r(AB_1)=2$이다. 실제로 $AB_1=I_2$이다.

$\text{im}B_2=\text{span}(e_2,e_3)$이므로 교집합은 $\text{span}(e_3)$이며 $r(AB_2)=2-1=1$이다. 직접 곱하면 $AB_2=\begin{pmatrix}0&0\\1&0\end{pmatrix}$이다.

두 경우 모두 $1=2+2-3\le r(AB_j)\le2$이다. 첫 경우는 상계, 두 번째는 하계에 등호가 성립한다.

### 문제 14. 계수 1인 두 행렬의 합

$A,B$는 모두 계수 1이며 열공간은 각각 $\text{span}(u)$, $\text{span}(s)$이고 대수적 행공간은 $\text{span}(v)$, $\text{span}(t)$이다. 두 일차원 부분공간의 교집합이 0일 필요충분조건은 두 생성벡터가 선형독립인 것이다. 따라서 정리 9.5에 의해

$$r(A+B)=2\iff (u,s)\text{가 독립이고 }(v,t)\text{도 독립이다}.$$

두 쌍 중 어느 한쪽이 종속이면 계수는 최대 1이다. 예를 들어 $s=u$이고 $t=-v$이면 $A+B=0$이다.

### 문제 15. 복소수의 전치와 켤레전치

$$\text{im}A^T=\text{span}((1,i)^T),\quad\text{im}A^*=\text{span}((1,-i)^T),\quad\ker A=\text{span}((-i,1)^T).$$

두 행렬은

$$A^TA=\begin{pmatrix}1&i\\i&-1\end{pmatrix},\qquad A^*A=\begin{pmatrix}1&i\\-i&1\end{pmatrix}$$

이며 둘 다 계수 1이다. 따라서 이 특정 행렬만으로 $r(A^TA)=r(A)$의 반례를 만들 수는 없다. 그러나 $B=A^T=(1,i)^T$이면 $B^TB=(1+i^2)=(0)$이므로 $r(B^TB)=0\ne1=r(B)$이다. 반면 $B^*B=(2)$는 계수 1이다. 이 차이는 복소수에서 켤레를 취하지 않은 제곱합이 양의 정부호성을 갖지 않기 때문에 발생한다.

### 문제 16. 멱등행렬과 사영

$$P^2=\begin{pmatrix}1&2\\0&0\end{pmatrix}=P.$$

$P(x,y)=(x+2y,0)$이므로 $\text{im}P=\text{span}((1,0))$이고 $\ker P=\text{span}((-2,1))$이다. 두 공간은 직합이지만 표준내적에서 직교하지 않는다.

$$I-P=\begin{pmatrix}0&-2\\0&1\end{pmatrix},\quad r(I-P)=1=2-r(P),\quad\text{tr}P=1.$$

$P^T\ne P$이고 핵과 상도 직교하지 않으므로 정사영이 아닌 대수적 사영이다.

### 문제 17. 정규방정식의 가해성과 적합값

$$X^TX=\begin{pmatrix}5&5\\5&5\end{pmatrix},\qquad X^Ty=(7,7)^T.$$

정규방정식은 $5(\beta_1+\beta_2)=7$ 하나와 동치다. 모든 해는

$$\boxed{\beta=(7/5-t,t)^T,\quad t\in\mathbb R}.$$

그리고 어떤 해를 선택해도 적합값은 $X\beta=(7/5,14/5,0)^T$이다. 잔차는 $y-X\beta=(-2/5,1/5,5)^T$이며

$$X^T(y-X\beta)=(0,0)^T$$

이므로 정규방정식을 실제로 만족한다. 그러나 $X\beta=y$는 세 번째 행에서 $0=5$를 요구하므로 가해가 아니다. 원래 방정식의 정확한 해가 존재하는 것과 정규방정식의 해가 존재하는 것은 다른 조건이다.

## 14. 기존 내용과 후속 장의 연결

| 원본 02의 내용 | 개정된 위치 |
|---|---|
| 선형성, 핵 및 상, 단사·전사·동형 | 1절, 4절 |
| 선형사상 공간·행렬 대응, 기저변환 | 2–3절 |
| 행렬 기본 연산, 전치·켤레전치, 특수행렬 정의 | 01장 8절에 통합, 02에서는 필요한 계수 성질을 사용. 직교·유니터리 및 Gram 기저는 04장, 에르미트·정규·멱영행렬은 05장 |
| 차원정리 | 4절에서 직접 증명과 제1동형정리의 연결 |
| 가우스 소거, 연립방정식 | 5절, RREF의 유일성은 6.3절 |
| 행계수·열계수, 네 기본 부분공간 | 6절, 7절에서 쌍대성을 이용한 별도 증명 |
| 선형범함수·쌍대공간·쌍대기저·쌍대사상 | 7절에 신설 |
| 계수 표준형 및 계수분해 | 8절에 신설 |
| 계수부등식, 행렬곱·합·결합 | 9절 |
| Gram 계수 등식, 정규방정식의 가해성 | 10절 |
| 기존 연습문제 및 수치 | 12–13절의 문제 1–7, 상세 풀이 추가 |

03장에서는 행렬식과 역행렬, 대각합, 블록행렬 및 행렬의 특수한 곱을 더 자세하게 다룬다. 04장에서는 내적과 직교성 및 정사영을 이용하여 열공간·영공간을 분석한다. 05–06장에서는 행렬의 스펙트럼 및 분해를 통해 계수의 새로운 계산법과 구조를 연구한다.

## 참고문헌

1. Sheldon Axler (2024), *Linear Algebra Done Right*, 4th ed., Springer. Chapter 3 (Linear Maps), 특히 §3B, §3C, §3E, §3F. [공개 교재](https://linear.axler.net/), [DOI](https://doi.org/10.1007/978-3-031-41026-0). 선형사상, 차원정리, 표현행렬, 몫공간, 쌍대성의 이론적 전개를 비교 검토하였다.
2. Gilbert Strang, MIT OpenCourseWare, *18.06 Linear Algebra*, [2010 강의](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/), [Lecture 10: The four fundamental subspaces](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-10-the-four-fundamental-subspaces/index.html). 가우스 소거, 행렬의 네 기본 부분공간과 계수.
3. Gilbert Strang, MIT OpenCourseWare, *18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning*, [Lecture 1: The Column Space of A Contains All Vectors Ax](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/resources/lecture-1-the-column-space-of-a-contains-all-vectors-ax/). $A=CR$ 계수분해의 구성과 행계수·열계수 관계.
4. W. Keith Nicholson, *Linear Algebra with Applications*, §1.2 Gaussian Elimination 및 §2.5. [공개 교재](https://math.libretexts.org/Bookshelves/Linear_Algebra/Linear_Algebra_with_Applications_%28Nicholson%29/01%3A_Systems_of_Linear_Equations/1.02%3A_Gaussian_Elimination). 기본행연산, REF·RREF의 정의와 유일성.
5. V. V. Prasolov, *Problems and Theorems in Linear Algebra*, §8 The rank of a matrix. 계수분해, Frobenius 및 Sylvester 계수부등식. [교재 PDF](https://nessie.ilab.sztaki.hu/~kornai/2023/Hopf/Resources/Prasolov__LinearAlgebra.pdf#page=58).

본문의 증명은 각 정의와 표기법에 맞추어 직접 전개하였으며, 수치 예제는 원래 문제를 유지하거나 개념에 맞추어 새로 구성하였다.
