# 2. 선형사상과 행렬

> **공통 표기.** 유한차원 벡터공간, 체 $F=\mathbb R$ 또는 $\mathbb C$를 기본으로 한다. 벡터는 열벡터이며 $A^*=\overline A^T$이다. 실수에서는 $A^*=A^T$이다. 내적은 두 번째 인수에 선형인 $\langle u,v\rangle=u^*v$를 사용한다. $r(A)=\operatorname{rank}A$, $\operatorname{Col}(A)=\operatorname{im}A$로 쓴다.

TODO: 개념 추가: 제1동형정리, 선형범함수와 쌍대공간, 쌍대기저와 쌍대사상, 계수분해와 계수 표준형

## 전체 학습 순서

[1. 대수구조와 벡터공간](linear_algebra_01_VectorSpaces.md) · [2. 선형사상과 계수](linear_algebra_02_LinearMapsAndRank.md) · [3. 행렬식과 행렬 연산](linear_algebra_03_DeterminantsAndMatrixOperations.md) · [4. 내적과 정사영](linear_algebra_04_InnerProductsAndProjections.md) · [5. 고윳값과 대각화](linear_algebra_05_EigenvaluesAndSpectralTheory.md) · [6. 양정치성과 행렬분해](linear_algebra_06_DefinitenessAndFactorizations.md) · [7. 행렬미적분과 최적화](linear_algebra_07_MatrixCalculusAndOptimization.md) · [8. 통계학과 데이터 분석](linear_algebra_08_StatisticsAndDataAnalysis.md)

## 2.1. 선형사상 (Linear map)

**정의.** $T:V\to W$가 모든 $u,v\in V$, $a,b\in F$에 대해 $T(au+bv)=aT(u)+bT(v)$를 만족하면 선형사상이다.

$$\ker T=\{v:T(v)=0\},\qquad \operatorname{im}T=\{T(v):v\in V\}.$$

핵과 상은 각각 $V,W$의 부분공간이다. 핵과 상에서 임의의 두 원소의 선형결합을 취하고 선형성을 적용하면 부분공간 판정 조건이 성립한다.

| 명칭 | 조건 |
|---|---|
| 단사(Injection) | $T(u)=T(v)\implies u=v$ |
| 전사(Surjection) | $\operatorname{im}T=W$ |
| 동형사상(Isomorphism) | 전단사인 선형사상 |
| 자기사상(Endomorphism) | $T:V\to V$ |
| 자기동형사상(Automorphism) | 가역인 자기사상 |

- 동형사상:   단사이면서 전사인 사상, 대수구조 동일함을 보이는데 필요!
  - '구조적으로 동일하다'는 뜻이지, 원소의 내용물 이 반드시 같아야 한다는 뜻은 아니다
  - domain, codomain 내용물이 같은것은 endomorphism임
  - 참고: 전단사: bijective

**정리.** $T$가 단사일 필요충분조건은 $\ker T=\{0\}$이다.

**증명.** 단사이면 $T(v)=T(0)=0$에서 $v=0$이다. 역으로 $T(u)=T(v)$이면 $T(u-v)=0$이므로 $u=v$이다. $\square$

합성은 선형사상이다. $S\circ T=I_V$일 때에만 $S$를 $T$의 왼쪽 역이라 하고, $T\circ S=I_W$일 때에만 오른쪽 역이라 한다. 두 조건을 만족하면 역함수이며, 선형인 전단사 사상의 역함수도 선형이다. 실제로 $T^{-1}(aw+bz)=aT^{-1}(w)+bT^{-1}(z)$는 양변에 $T$를 적용하여 확인한다.

**여러 선형사상 예시**  
$L : V \to W$가 선형사상이고 $v \in V$일 때,
1. $L(v) = \mathbf{0}$ : 영사상(zero map)
2. $L(v) = v$ : identity map
3. $L(v) = kv$  (단, $k$는 스칼라)
4. $L(v) = Mv$  
   (단, $M \in M_{m \times n}(F)$, $V = F^n$, $W = F^m$)
5. $L(v) = \langle v, v_0 \rangle$  (단, $v_0 \in V$)   

등등 

### 선형성, 핵과 상의 예제

영사상은 모든 $v$에 대해 $T(v)=0_W$인 사상이며, 항등사상과 스칼라배 사상은 같은 정의역·공역을 갖는 자기사상이다. 행렬 $A$를 곱하는 사상 $x\mapsto Ax$는 항상 선형이다. 고정된 $u\in V$에 대해 $v\mapsto\langle u,v\rangle$도 이 노트의 내적 규약에서는 선형이다. 반면 $v\mapsto\langle v,u\rangle$은 복소 벡터공간에서 켤레선형이다.

FIXME: 	복소내적의 켤레선형사상을 선형사상으로 설명

**반례.** $T(x)=Ax+b$에서 $b\ne0$이면 $T(0)=b\ne0$이므로 선형사상이 아니다. 이는 아핀사상이다. 또한 $T(x)=x^2$는 실수의 덧셈과 스칼라배를 보존하지 않는다.

핵은 $T$에 의해 소실되는 방향이고, 상은 실제로 도달할 수 있는 벡터의 집합이다. 예로 $T(x,y,z)=(x+y,z)$이면 $\ker T=\operatorname{span}(1,-1,0)^T$, $\operatorname{im}T=\mathbb R^2$이다. 서로 다른 $(x,y,z)$가 같은 상을 가질 수 있으므로 단사가 아니지만 전사다.

**합성의 선형성.** $T:V\to W$, $S:W\to U$에 대해 $(S\circ T)(av+bw)=S(aT(v)+bT(w))=a(S\circ T)(v)+b(S\circ T)(w)$이다. 왼쪽 역 $S$가 존재하면 $T(v)=T(w)$에 $S$를 적용하여 $v=w$이므로 단사다. 오른쪽 역이 존재하면 모든 $w$는 $T(Sw)$로 표현되어 전사다. 유한차원에서는 단사 사상은 상의 기저를 공역 기저로 확장하여 왼쪽 역을 구성하고, 전사 사상은 공역 기저의 원상을 각각 선택하여 오른쪽 역을 구성할 수 있다.

## 2.2. 좌표와 행렬표현

>선형대수학의 기본정리 (추상대수/벡터공간론의 기본정리)
>**유한차원 벡터공간 사이의 선형사상은 기저를 고정하면 행렬과 일대일 대응한다**
>
>$F$-벡터공간 $V,\ W$에 대해
>$V$에서 $W$로의 선형사상들의 집합을
>$\mathcal{L}(V,W)$라 하고,
>다음과 같이 스칼라곱 및 덧셈을 정의한다. ($v\in V,\ k\in F$)
>
>1. $(L_1+L_2)(v)=L_1(v)+L_2(v)$
>2. $(kL)(v)=kL(v)$
>
>이제 $F$ 위의 $m\times n$ 행렬들의 집합을 $M_{m\times n}(F)$라 하고
>두 사상 $f,g$를 다음과 같이 정의한다.
>* 두 대수구조 $(\mathcal{L}(V,W), +, \cdot)$과 $(M_{m\times n}(F), +, \cdot)$ 의 동치를 보려고 함 !!
>* $f:\mathcal{L}(V,W)\to M_{m\times n}(F)$
>
>* $f(L)=[L]_{B_V}^{B_W}=M$
>
>* $g:M_{m\times n}(F)\to \mathcal{L}(V,W)$
>
>* $g(M)=L_M \quad {이때} \big(\,\left[L_M(v)\right]_{B_W}=M\left[v\right]_{B_V}\,\big)$
>
>**기호 정의** 
>1. $B_V$는 $V$의 기저, $B_W$는 $W$의 기저
>  - 즉 기저의 원소들은 순서가 정해져 있고 바뀌지 않는다
>2. 벡터 $v\in V$가
>   $v=k_1v_1+\cdots+k_nv_n$이라면
>   $$[v]_{B_V}=(k_1,\dots,k_n)^T$$
>
>  - 즉 $v$의 원소들을 $B_V$의 기저벡터들로 표현한 계수들의 tuple을 column으로 표현한 것
>
>3. $[L]^{B_V}_{B_W}$는
>   $([L(v_1)]_{B_W},\dots,[L(v_n)]_{B_W})$
>   - $[L(v_1)]_{B_W}$는 칼럼벡터고, 그래서 쭉 hstack하면 행렬이 된다.
>
>**증명**  
> FIXME: 벡터공간의 동형과 행렬표현의 동형 증명을 혼용
>>**증명 스케치**  
>>f에 대해 선형사상 증명(additivity, homogeneity 증명)  
>>f가 동형사상 증명 (injective, surjective 증명)  
>>g에 대해 선형사상 증명(additivity, homogeneity 증명)  
>>g가 동형사상 증명 (injective, surjective 증명  
>>f와 g는 역사상 관계 증명 ($f\cdot g, g\cdot f$ 항등사상 증명)
>>
>>: 두 벡터공간 $V,W$ 가 $\dim V=\dim W=n$, 기저 $B_V=\{v_1,\dots,v_n\}$, $B_W=\{w_1,\dots,w_n\}$ 일 때 $f,g$ 를 동형사상으로 구성한다.
>
>**1. $f$가 선형사상:**  
>정의 $f(v_i)=w_i\ (1\le i\le n)$, 선형확장 $f(\sum a_i v_i)=\sum a_i w_i$.
>
>(1) Additivity:
>
>$$
>f(u+v)=f(\sum a_i v_i+\sum b_i v_i)
>=\sum (a_i+b_i)w_i
>=\sum a_i w_i+\sum b_i w_i
>=f(u)+f(v)
>$$
>
>(2) Homogeneity:
>
>$$
>f(kv)=f(\sum k a_i v_i)
>=\sum (k a_i) w_i
>=k\sum a_i w_i
>=k f(v)
>$$
>
>**2. $f$가 동형사상:**  
>
>(1) 단사(injective):  
>$f(v_1)=f(v_2)$ 라고 하자.  
>두 벡터를 기저에 대해 전개하면 $f\left(\sum a_i v_i\right) =f\left(\sum b_i v_i\right)$  
>즉 $\sum a_i w_i = \sum b_i w_i$
>
>$W$의 기저 $\{w_i\}$ 가 선형독립이므로 $A_i = b_i \quad (1\le i\le n)$
>
>따라서 $\sum a_i v_i = \sum b_i v_i$
>
>즉 $v_1=v_2$.  
>따라서 $f$는 단사이다.  
>
>(2) 전사(surjective):  
>임의의 $w\in W$ 대해 $w=\sum b_i w_i$ 이므로 $w=f\left(\sum b_i v_i\right)$
>
>즉 $f(V)=W$.
>
>**3. $g$가 선형사상:**  
>정의 $g(w_i)=v_i$.  
>Additivity:
>
>$$
>g(w+w')=g(\sum c_i w_i+\sum d_i w_i)
>=\sum (c_i+d_i)v_i
>=g(w)+g(w')
>$$
>Homogeneity:
>
>$$
>g(k w)=g(\sum k c_i w_i)
>=\sum (k c_i)v_i
>=k\sum c_i v_i
>=k g(w)
>$$
>
>**4. $g$가 동형사상:**  
>기저의 대응으로 $g(w_1)=v_1,\dots,g(w_n)=v_n$.  
>$f$와 동일한 방식으로 $g(v_1)=g(v_2) \Rightarrow v_1=v_2$ 로 단사,  
>임의의 $v=\sum a_i v_i$ 를 $g(\sum a_i w_i)$ 로 표현하여 전사.
>
>**5. $f,g$가 서로 역함수:**  
>기저에서  $g(f(v_i))=g(w_i)=v_i,\qquad f(g(w_i))=f(v_i)=w_i$
>
>선형확장으로 모든 $v\in V$, $w\in W$ 대해 $g(f(v))=v,\quad f(g(w))=w$
>
>즉 $g\circ f=I_V,\ f\circ g=I_W$.
>
>결론: $f,g$는 서로 역사상이며 $V$와 $W$는 동형.
>
>---

순서가 있는 기저 $B=(v_1,\ldots,v_n)$에 대해 $[v]_B=(a_1,\ldots,a_n)^T$를 좌표벡터라 한다. $C=(w_1,\ldots,w_m)$이라 할 때

$$[T]_{C\leftarrow B}=\begin{bmatrix}[T(v_1)]_C&\cdots &[T(v_n)]_C\end{bmatrix}.$$

**정리 (선형사상과 행렬의 대응).** $\mathcal L(V,W)\cong M_{m\times n}(F)$이다. $m=n$일 필요는 없다.

**증명.** $v=\sum_i a_iv_i$이면 $[T(v)]_C=\sum_i a_i[T(v_i)]_C=[T]_{C\leftarrow B}[v]_B$이다. 따라서 행렬이 같은 두 선형사상은 모든 벡터에서 같아 단사다. 임의의 $m\times n$ 행렬 $A$에 대해 $T_A(v)=[\cdot]_C^{-1}(A[v]_B)$로 정의하면 선형이며 표현행렬이 $A$이므로 전사다. 각 열에 선형성을 적용하면 이 대응 자체도 선형이다. $\square$

따라서 $\dim\mathcal L(V,W)=mn$이다. 특히 유한차원 두 벡터공간이 동형일 필요충분조건은 차원이 같다는 것이다. 이는 위의 행렬표현 정리와 별개의 정리다.

**기저변환.** $P$의 열이 새로운 기저의 벡터를 기존 기저로 표현한 좌표이면 $[v]_{\rm old}=P[v]_{\rm new}$이다. 자기사상의 두 표현행렬은 $A_{\rm new}=P^{-1}A_{\rm old}P$를 만족한다. 입력과 출력 기저를 각각 $P,Q$로 변경하면 $A_{\rm new}=Q^{-1}AP$이다.

### 같은 차원의 벡터공간은 왜 동형인가

$B=(v_1,\ldots,v_n)$, $C=(w_1,\ldots,w_n)$가 각각 $V,W$의 기저라고 하자. $T(\sum_i a_iv_i)=\sum_i a_iw_i$로 정의한다. 기저표현은 유일하므로 함수의 정의가 모호하지 않다. 계수별 덧셈과 스칼라배로 선형성이 성립한다. $T(v)=0$이면 $w_i$들의 독립성이 모든 $a_i=0$을 의미하므로 단사다. 임의의 $w=\sum_i b_iw_i$는 $T(\sum_i b_iv_i)$이므로 전사다. 역은 $S(\sum_i a_iw_i)=\sum_i a_iv_i$이다. $ST=I_V$, $TS=I_W$를 직접 확인할 수 있다. 이는 $\mathcal L(V,W)\cong M_{m\times n}(F)$의 명제와 구별해야 한다.

### 좌표사상과 합성행렬

$\mathcal L(V,W)$는 선형사상의 집합에 점별 연산 $(S+T)(v)=S(v)+T(v)$, $(cT)(v)=cT(v)$를 부여한 벡터공간이다. 각 연산의 결과가 선형사상임은 선형성 조건에 대입해 확인할 수 있으며, 벡터공간 공리는 공역 $W$의 공리에서 상속된다. 좌표사상을 $\phi_B(v)=[v]_B$, $\phi_C(w)=[w]_C$로 쓰자. 기저를 고정한 행렬 대응 $\Phi(T)=[T]_{C\leftarrow B}$에 대해 각 열을 비교하면 $\Phi(S+T)=\Phi(S)+\Phi(T)$와 $\Phi(cT)=c\Phi(T)$가 성립한다. 역대응 $\Psi(A)=\phi_C^{-1}\circ A\circ\phi_B$도 선형이고 $\Phi\circ\Psi=I_{M_{m\times n}(F)}$, $\Psi\circ\Phi=I_{\mathcal L(V,W)}$이다. 이들이 서로 역사상이라는 사실이 두 대수구조의 동형을 완성한다.

$\phi_B:V\to F^n$을 $\phi_B(v)=[v]_B$로 정의한다. 그러면 $[T]_{C\leftarrow B}$는 $\phi_C\circ T\circ\phi_B^{-1}$의 표준행렬이다. 따라서 합성 $S\circ T$의 표현행렬은 $[S]_{D\leftarrow C}[T]_{C\leftarrow B}$다. 행렬곱의 순서는 사상의 합성 순서와 정확히 일치한다.

**예제 (다항식의 미분).** $V=P_2$, $W=P_1$, 기저 $B=(1,t,t^2)$, $C=(1,t)$에서 $T(p)=p'$라 하자. 각 기저벡터의 상은 $0,1,2t$이므로 표현행렬은 $A=\begin{pmatrix}0&1&0\\0&0&2\end{pmatrix}$이다. $[a+bt+ct^2]_B=(a,b,c)^T$일 때 $A(a,b,c)^T=(b,2c)^T$이다. 이처럼 추상적인 연산자도 적절한 기저를 고정하면 행렬로 표현된다.

### 기저변환의 방향 검증

예를 들어 $A=\begin{pmatrix}2&1\\0&3\end{pmatrix}$, 새 기저 $b_1=(1,0)^T,b_2=(1,1)^T$이면 $P=\begin{pmatrix}1&1\\0&1\end{pmatrix}$이다. $AP=\begin{pmatrix}2&3\\0&3\end{pmatrix}$, $P^{-1}AP=\begin{pmatrix}2&0\\0&3\end{pmatrix}$이다. 새로운 좌표를 먼저 기존 좌표로 바꾼 뒤 $A$를 적용하고 다시 새 좌표로 되돌리므로 순서는 $P^{-1}AP$가 된다.

## 2.3. 행렬과 기본 연산

행렬 $A=(a_{ij})\in F^{m\times n}$에서 $i$는 행, $j$는 열 인덱스다. 덧셈, 스칼라배는 성분별로 정의한다. $A\in F^{m\times n}$, $B\in F^{n\times p}$이면

$$ (AB)_{ij}=\sum_{k=1}^n a_{ik}b_{kj},\quad AB\in F^{m\times p}.$$

행렬곱은 사상의 합성을 나타낸다. $(AB)C=A(BC)$는 양변 성분이 $\sum_{j,k}a_{ij}b_{jk}c_{k\ell}$로 같기 때문이다. 일반적으로 $AB\ne BA$이며 두 곱이 모두 정의되지 않을 수 있다.

| 종류 | 정의 |
|---|---|
| 항등행렬 | $I_n$ |
| 대각행렬 | $a_{ij}=0$ ($i\ne j$) |
| 삼각행렬 | 대각 위 또는 아래 성분이 모두 0 |
| 대칭행렬 | $A^T=A$ |
| 반대칭행렬 | $A^T=-A$ |
| 에르미트행렬 | $A^*=A$ |
| 직교·유니터리행렬 | 정사각이며 $A^*A=I$ |
| 멱등행렬 | $A^2=A$ |
| 정규행렬 | $A^*A=AA^*$ |

전치와 수반의 핵심 성질은 $(AB)^*=B^*A^*$, $(A^*)^*=A$이다. 복소수에서는 수반이 켤레선형이므로 $(aA)^*=\bar a A^*$이다.

직교·유니터리행렬은 내적과 노름을 보존한다. 실제로 $\langle Qx,Qy\rangle=x^*Q^*Qy=x^*y$이다. 직사각행렬에서는 $Q^*Q=I$가 열들의 정규직교성을 뜻하고 $QQ^*=I$는 행들의 정규직교성을 뜻하므로 두 조건을 구별해야 한다. $u,v$가 영이 아닌 열벡터이면 외적 행렬 (outer product) $uv^*$는 계수 1이고, 정사각일 때 $(uv^*)^2=(v^*u)uv^*$이다. 이 연산은 3차원 벡터곱과 다르다.

### 기본 성분, 전치와 수반의 계산

행렬에서 주대각선은 $(i,i)$ 위치들의 집합이다. 영행렬은 모든 성분이 영이며, 정사각행렬은 행과 열 수가 같다. 행렬의 크기 $m\times n$은 원소 배열의 구조이며 길이 또는 노름과 다르다.

$A^2$는 정사각행렬의 곱 $AA$이며, $A^TA$나 $AA^T$를 뜻하지 않는다. 예를 들어 $A=\begin{pmatrix}1&2\\0&1\end{pmatrix}$이면 $A^2=\begin{pmatrix}1&4\\0&1\end{pmatrix}$이고 $A^TA=\begin{pmatrix}1&2\\2&5\end{pmatrix}$이다.

$(AB)^T$의 $(i,j)$ 성분은 $(AB)_{ji}=\sum_k a_{jk}b_{ki}=\sum_k(B^T)_{ik}(A^T)_{kj}$이므로 $(AB)^T=B^TA^T$이다. 수반에서는 켤레까지 취하여 $(AB)^*=B^*A^*$를 얻는다. 연속해서 적용하면 $(A_1\cdots A_k)^*=A_k^*\cdots A_1^*$이다.

**예제.** $A=\begin{pmatrix}1+2i&3-i\\4&-2+5i\end{pmatrix}$의 수반은 $A^*=\begin{pmatrix}1-2i&4\\3+i&-2-5i\end{pmatrix}$이다. 에르미트행렬의 대각원소는 $a_{ii}=\overline{a_{ii}}$이므로 실수다. 반에르미트행렬 $A^*=-A$의 대각원소는 순허수다. 모든 정사각행렬은 $(A+A^*)/2+(A-A^*)/2$로 자기수반 부분과 반자기수반 부분의 합으로 분해된다. 실수 반대칭행렬의 대각원소는 모두 0이다.

두 실수 대칭행렬의 곱 $AB$가 대칭일 필요충분조건은 $AB=BA$이다. 실제로 $(AB)^T=BA$이다. 자기수반행렬에 대해서도 같은 논리가 성립한다. 하나의 자기수반행렬의 양의 정수 거듭제곱은 모두 자기수반이다.

## 2.4. 계수-널리티 정리 (Rank–nullity theorem, 차원정리)

**정리.** $T:V\to W$, $\dim V=n<\infty$이면

$$\dim V=\dim\ker T+\dim\operatorname{im}T.$$

**증명.** 핵의 기저 $(v_1,\ldots,v_k)$를 $V$의 기저 $(v_1,\ldots,v_n)$로 확장한다. $T(v_1)=\cdots=T(v_k)=0$이므로 $T(v_{k+1}),\ldots,T(v_n)$은 상을 생성한다. 이들의 결합이 0이면 $\sum_{i>k} a_iv_i\in\ker T$이므로 핵의 기저로도 표현된다. 전체 기저의 독립성에 의해 $a_i=0$이다. 그러므로 $\dim\operatorname{im}T=n-k$이다. $\square$

따라서 $\dim V>\dim W$이면 단사일 수 없고, $\dim V<\dim W$이면 전사일 수 없다. 차원이 같으면 단사와 전사가 동치다. 여기서 비둘기집 원리와 유사한 차원 제약을 얻지만, 집합의 유한 원소 수를 세는 원리와 구별한다.

### 차원정리의 각 단계와 구조적 의미

차원정리의 증명에서 다음 두 가지를 독립적으로 확인해야 한다. 먼저 핵의 기저를 확장한 전체 기저 $(v_1,\ldots,v_n)$의 임의 벡터 $v=\sum_i c_iv_i$에 대해 $Tv=\sum_{i=k+1}^nc_iTv_i$이다. 따라서 상의 모든 원소를 후보 벡터들로 표현할 수 있다. 반대로 후보들의 결합 $\sum_{i=k+1}^n c_iTv_i=0$이라면 $u=\sum_{i=k+1}^n c_iv_i\in\ker T$이다. 따라서 $u=\sum_{j=1}^k d_jv_j$이고, 두 표현을 빼면 전체 기저의 독립성으로 $c_{k+1}=\cdots=c_n=d_1=\cdots=d_k=0$이다. 생성과 독립을 모두 만족하므로 후보들이 실제 상의 기저다. 이 과정 이전에 상의 차원이 $n-k$라고 가정해서는 안 된다.

이 증명은 $V=\ker T\oplus U$인 여부분공간 $U=\operatorname{span}(v_{k+1},\ldots,v_n)$를 구성한 것이기도 하다. 제한사상 $T|_U:U\to\operatorname{im}T$는 동형이다. 따라서 핵에 속한 방향은 소실되고, 나머지 방향은 상의 좌표에 대응한다. 여부분공간은 일반적으로 유일하지 않으며 직교여공간은 내적이 있을 때에만 정의된다.

$\dim V=\dim W=n$일 때 전사이면 $r(T)=n$, 차원정리로 핵의 차원은 0이어서 단사다. 반대로 단사이면 핵 차원이 0이고 상의 차원이 $n$이다. $\operatorname{im}T\subseteq W$이고 두 공간 차원이 같으므로 $\operatorname{im}T=W$이다. 이 결과는 무한차원에서는 일반적으로 성립하지 않는다. 예컨대 수열공간의 오른쪽 이동은 단사이면서 전사가 아니다.

>### ① 따름정리
>차원이 같은 두 유한 차원 벡터공간
>$V,\ W$ 사이의 선형사상 $L$이 정의되어 있으면:
>
>$L$은 전사 $\Leftrightarrow$ 단사 $\Leftrightarrow$ 전단사
>
>- 증명  
>
>(1) L이 전사면 L이 단사  
>가정:  
>$\dim(V) = \dim(W) = n$  
>만약 $L$이 전사라면, $\dim(\text{im}L) = \dim(W) = n$  
>Rank–Nullity 정리에 의해,  
>$\dim(V) = \dim(\ker L) + \dim(\text{im}L)$  
>$\Rightarrow n = \dim(\ker L) + n$  
>$\Rightarrow \dim(\ker L) = 0$  
>$\Rightarrow \ker L = \{\mathbf{0}\}$  
>  
>Let: $\forall v_1, v_2 \in V,\ L(v_1)=L(v_2) $  
>$L(v_1) - L(v_2) = \mathbf{0}$  
>$\Rightarrow L(v_1 - v_2) = \mathbf{0}$  
>그런데, 0벡터가 되는 원상은 아까 0벡터밖에 없었다.  
>$v_1 - v_2 = \mathbf{0}$  
>$\Rightarrow v_1 = v_2$  
>따라서 전사이면 단사다.  
>
>(2) L이 단사이면 L이 전사  
>가정:  $\dim(V)=\dim(W)=n$ 이고,  $L:V\to W$ 가 단사이다.  
>단사이면 $L(v)=\mathbf{0} \Rightarrow v=\mathbf{0}$ 이므로 $\ker L = \{0\}$.  
>따라서
>$\dim(\ker L) = 0$.
>
>Rank–Nullity 정리에 의해,
>
>$$
>n = 0 + \dim(\text{im}L)
>$$
>
>따라서,
>
>$$
>\dim(\text{im}L) = n
>$$
>
>그런데 $\text{im}L \subseteq W$ 이고,
>$\dim(W)=n$ 이므로,
>
>$$
>\text{im}L = W
>$$
>
>즉, $L$은 전사이다.
>
>### ② 비둘기집 원리
>공집합이 아닌 두 유한집합 $A,B$의 크기가 같을 때 함수 $f:A\to B$는 다음을 만족한다:
>
>$f$가 전사 ⇔ $f$가 단사 ⇔ $f$가 전단사

## 2.5. 가우스 소거와 연립방정식

연립일차방정식을 $Ax=b$로 나타낸다. 기본 행연산은 두 행 교환, 영이 아닌 스칼라로 행을 곱하기, 다른 행의 배수를 더하기다. 각 연산은 가역인 기본행렬을 왼쪽에 곱하는 것과 같다. 따라서 첨가행렬 $[A\mid b]$에 같은 행연산을 적용해도 해집합이 유지된다.

가우스 소거는 행 사다리꼴 (REF)을, 가우스–조던 소거는 기약 행 사다리꼴 (RREF)을 구한다. 피벗 변수는 종속적으로 정해지며 자유변수가 존재하면 해를 매개변수로 표현한다.

**예제.** $x+2y=3$, $2x+4y=6$은 두 번째 행에서 첫 번째 행의 두 배를 빼면 $0=0$이 된다. $y=t$로 지정할 때 모든 해는 $(3-2t,t)^T$이다. 두 번째 우변만 7로 바꾸면 소거 후 $0=1$이 되므로 해가 없다.

**정리 (해의 존재와 유일성).** $A\in F^{m\times n}$에 대해 다음이 동치다.

$$Ax=b\text{가 가해}\iff b\in\operatorname{Col}(A)\iff r(A)=r([A\mid b]).$$

**증명.** $Ax$는 열들의 선형결합이다. $\operatorname{Col}(A)\subseteq\operatorname{Col}([A\mid b])$이고, 두 공간의 차원이 같다는 것은 두 공간이 같다는 뜻이다. $\square$

특수해 $x_0$가 존재하면 모든 해는 $x_0+\ker A$이다. 따라서 해가 존재할 때 유일성은 $r(A)=n$과 동치다. $F=\mathbb R,\mathbb C$에서 $r(A)<n$이면 무한히 많은 해가 존재한다.

### 기본행렬과 REF, RREF의 정확한 정의

기본행렬은 $I_m$에 기본 행연산 하나를 적용한 행렬이다. $E_{ij}$를 표준 행렬단위라 하면 $i\ne j$에서 $i$번째 행에 $c$배의 $j$번째 행을 더하는 연산은 $I+cE_{ij}$를 왼쪽에 곱하는 것과 같다. 역은 $I-cE_{ij}$이다. 행의 스칼라배는 해당 대각원소를 영이 아닌 $c$로 변경한 행렬이며, 행 교환은 해당 순열행렬이다. 각각 역연산이 존재하므로 해집합이 보존된다.

행 사다리꼴은 영인 행이 맨 아래에 있고, 각 비영 행의 첫 비영 성분(피벗)이 아래로 갈수록 오른쪽에 위치하며 각 피벗 아래가 0인 형태다. 기약 행 사다리꼴은 추가로 각 피벗이 1이고 그 피벗 열의 다른 모든 성분이 0인 형태다. 직사각행렬에서도 정의된다. 피벗이 반드시 주대각선 전체를 차지하는 것은 아니다.

**예제.** $x+2y=5$, $2x+3y=8$을 풀자.

$$\left[\begin{array}{cc|c}1&2&5\\2&3&8\end{array}\right]\xrightarrow{R_2-2R_1}\left[\begin{array}{cc|c}1&2&5\\0&-1&-2\end{array}\right]\xrightarrow{-R_2}\left[\begin{array}{cc|c}1&2&5\\0&1&2\end{array}\right]\xrightarrow{R_1-2R_2}\left[\begin{array}{cc|c}1&0&1\\0&1&2\end{array}\right].$$

따라서 유일해는 $(1,2)^T$이다. 역행렬로 구하면 $A^{-1}=\begin{pmatrix}-3&2\\2&-1\end{pmatrix}$이므로 $A^{-1}(5,8)^T=(1,2)^T$로 일치한다.

일반해에 관한 증명: $Ax_0=b$라 하고 임의의 해 $x$에 대해 $A(x-x_0)=0$이므로 $x-x_0\in\ker A$이다. 역으로 $z\in\ker A$이면 $A(x_0+z)=b$이다. 따라서 해집합은 아핀공간 $x_0+\ker A$이며, 자유변수 수는 $n-r(A)$이다. 행이 과다한 과잉결정 방정식에서도 해가 존재할 수 있고, 행이 적은 과소결정 방정식이 언제나 가해인 것은 아니다.

## 2.6. 네 기본 부분공간과 계수

계수 (rank) $r(A)$는 열공간의 차원이다. 행공간의 차원과도 같다. 행 소거 후 비영 행들은 서로 다른 피벗으로 인해 독립이다. 피벗 열은 독립이고 나머지 열을 생성하므로 두 차원은 모두 피벗 개수다. 행연산은 행공간을 보존하고 열 사이의 선형종속 관계도 보존한다.

복소수에서는 행공간을 $\operatorname{im}A^*$로 정의하여 내적과 일관되게 사용한다.

| 공간 | 주변 공간 | 차원 |
|---|---|---|
| 열공간 $\operatorname{im}A$ | $F^m$ | $r$ |
| 왼쪽 영공간 $\ker A^*$ | $F^m$ | $m-r$ |
| 행공간 $\operatorname{im}A^*$ | $F^n$ | $r$ |
| 영공간 $\ker A$ | $F^n$ | $n-r$ |

**정리.** $(\operatorname{im}A)^{\perp}=\ker A^*$, $(\operatorname{im}A^*)^{\perp}=\ker A$이다.

**증명.** 모든 $x$에 대해 $\langle Ax,y\rangle=x^*A^*y=0$일 필요충분조건은 $A^*y=0$이다. 두 번째는 $A^*$에 첫 번째를 적용한다. $\square$

이 관계와 직교분해를 합치면 Strang의 네 기본 부분공간에 관한 정리를 얻는다.

### 네 부분공간의 기저를 직접 구하는 방법

$A\in\mathbb R^{m\times n}$의 RREF를 $R$이라 하자. 열공간의 기저는 **원래 행렬 $A$의 피벗 열**을 선택해야 한다. 행연산은 열공간 자체를 일반적으로 보존하지 않으나 열들의 종속관계와 피벗 위치를 보존한다. 행공간의 기저는 $R$의 비영 행들이다. 영공간의 기저는 RREF에서 자유변수를 하나씩 1로, 나머지를 0으로 설정하여 얻는다. 좌영공간은 $A^T$의 영공간으로 동일한 절차를 적용한다.

예를 들어 $A=\begin{pmatrix}1&2&1\\2&4&2\end{pmatrix}$이면 $R=\begin{pmatrix}1&2&1\\0&0&0\end{pmatrix}$이다. 열공간의 기저는 $(1,2)^T$, 행공간의 기저는 $(1,2,1)^T$, 영공간의 기저는 $(-2,1,0)^T,(-1,0,1)^T$, 좌영공간의 기저는 $(-2,1)^T$이다. 차원은 순서대로 $1,1,2,1$이다. $F^3=\operatorname{im}A^*\oplus_\perp\ker A$, $F^2=\operatorname{im}A\oplus_\perp\ker A^*$로 분해된다. 두 정의역이 서로 다르다는 점에 주의한다.

## 2.7. 계수의 성질

| 조건 | 결론 |
|---|---|
| $A\in F^{m\times n}$ | $0\le r(A)\le\min(m,n)$ |
| 가역 $P,Q$ | $r(PAQ)=r(A)$ |
| 곱이 정의됨 | $r(AB)\le\min(r(A),r(B))$ |
| $A$와 $B$의 공통 내측 차원이 $k$ | $r(AB)\ge r(A)+r(B)-k$ (Sylvester 부등식) |
| 같은 크기의 $A,B$ | $r(A+B)\le r(A)+r(B)$ |
| $F=\mathbb R,\mathbb C$ | $r(A^*A)=r(AA^*)=r(A)$ |

**증명.** $\operatorname{im}(AB)=A(\operatorname{im}B)\subseteq\operatorname{im}A$이고, $A$로 제한된 사상의 차원정리에 따라 $r(AB)=r(B)-\dim(\operatorname{im}B\cap\ker A)$이다. 교집합의 차원이 $k-r(A)$ 이하이므로 곱의 상계와 하계를 얻는다. 합은 $\operatorname{im}(A+B)\subseteq\operatorname{im}A+\operatorname{im}B$를 이용한다. 가역 행렬은 차원을 보존한다. 마지막 성질은 $A^*Ax=0\implies x^*A^*Ax=\|Ax\|^2=0$에서 $\ker A^*A=\ker A$임을 보이고 차원정리를 적용한다. $\square$

### 추가 계수 공식 및 증명

**Frobenius 계수부등식.** 곱 $AB$, $BC$, $ABC$가 정의될 때

$$r(AB)+r(BC)\le r(B)+r(ABC).$$

**증명.** $W=\operatorname{im}B$, $U=\operatorname{im}(BC)\subseteq W$라 하자. $A|_W$의 핵 차원은 $r(B)-r(AB)$이고, $A|_U$의 핵 차원은 $r(BC)-r(ABC)$이다. $U\cap\ker A\subseteq W\cap\ker A$이므로 후자가 전자 이하이며 정리된다. $\square$ 이는 Sylvester 부등식을 확장한 것이다.

**수평 결합.** 행 수가 같은 두 행렬에 대해 $r([A\ B])=r(A)+r(B)-\dim(\operatorname{im}A\cap\operatorname{im}B)$이다. 이는 1장의 부분공간 합 공식에 적용한 것이다. 두 열공간이 직교하는 조건은 $A^*B=0$과 동치이고, 이때 수평 결합의 계수는 합이다. 그러나 같은 크기의 열벡터 $A=(1,0)^T,B=(0,1)^T$는 열공간이 직교해도 $r(A+B)=1\ne2$이다.

두 자기수반 정사각행렬의 열공간이 직교하면 $AB=BA=0$이다. 이때 $Ax+Bx=0$에서 양변의 성분은 직교하므로 $Ax=Bx=0$이다. 따라서 $\ker(A+B)=\ker A\cap\ker B=(\operatorname{im}A+\operatorname{im}B)^\perp$. 차원정리로 $r(A+B)=r(A)+r(B)$이다.

**블록 대각행렬.** $r(A\oplus B)=r(A)+r(B)$이다. 두 블록의 열들이 서로 다른 좌표영역에 속하므로 직합이다. Kronecker 곱의 계수는 $r(A\otimes B)=r(A)r(B)$이다. 이는 6장의 SVD와 $(A\otimes B)$의 특잇값을 이용하거나 각각 가역 행·열변환으로 $I_{r(A)}\oplus0$, $I_{r(B)}\oplus0$으로 환원하여 증명한다. 일반 행렬곱의 계수와 혼동하지 않는다.

**최대계수.** $m\times n$ 행렬에서 $r(A)=n$이면 최대 열계수, $r(A)=m$이면 최대 행계수다. 전자는 단사, 후자는 전사와 동치다. 정사각이면 두 조건이 동치다. $A^*A$와 $AA^*$의 계수는 동일하지만 크기와 가역성은 다를 수 있다. 예를 들어 $A$가 $m>n$인 최대 열계수 행렬이면 $A^*A$는 가역이지만 $AA^*$는 특이하다.

**추가 항등식.** $PXX^*=QXX^*$이면 $PX=QX$이다. $D=P-Q$라 두면 $DXX^*=0$이다. 오른쪽에 $D^*$를 곱하여 $(DX)(DX)^*=0$을 얻고, 대각합이 $\|DX\|_F^2=0$임을 이용하면 된다. $X$가 단일 열벡터인 경우뿐 아니라 임의 크기의 행렬에도 성립한다.

---


# 4. 계수정리 (Rank Equality Theorem)

## (1) 관련 용어
행렬 $M \in M_{m \times n}(F)$ 에 대하여

* **열공간 (Column Space)**:  
  $M$의 열벡터들이 생성하는 부분공간  
  열계수: $\text{col\text{-}rank}(M)$

* **행공간 (Row Space)**:  
  $M$의 행벡터들이 생성하는 부분공간  
  행계수: $\text{row\text{-}rank}(M)$

* **영공간 (Null Space)**:  
  연립방정식 $Mx = 0$ 의 해공간  
  널리티: $\text{nullity}(M)$


## (2) 계수정리
$$
\text{col\text{-}rank}M = \text{row\text{-}rank}M
$$

이 차원을 행렬 **$M$의 계수 rank M**이라 한다.

## ③ Rank–Nullity 정리
행렬 $M\in M_{m\times n}(F)$에 대하여:

$$
n = \text{rank}M + \text{nullity}M
$$

(차원정리와 대꾸됨!)

## 선형대수학의 기본정리 (Fundamental Theorem of Linear Algebra, Strang 계열)

### (1) 네 부분공간(Four Fundamental Subspaces)
행렬 $A \in \mathbb{R}^{m \times n}$에 대하여 다음 네 가지 부분공간이 정의된다:

| 부분공간 | 기호 | 정의 | 차원 |
|---------|------|------|------|
| **열공간** | $\mathrm{Col}(A)$ | $A$의 열벡터들이 생성하는 $\mathbb{R}^m$의 부분공간 | $\mathrm{rank}(A)$ |
| **행공간** | $\mathrm{Row}(A)$ | $A^T$의 열공간 = $A$의 행벡터들이 생성하는 $\mathbb{R}^n$의 부분공간 | $\mathrm{rank}(A)$ |
| **영공간** | $\mathrm{Null}(A)$ | $A\mathbf{x}=\mathbf{0}$의 해공간 | $\mathrm{nullity}(A)$ |
| **좌영공간** | $\mathrm{Null}(A^T)$ | $A^T\mathbf{y}=\mathbf{0}$의 해공간 | $m - \mathrm{rank}(A)$ |

### (2) 기본정리의 핵심 관계식

$$
\begin{align}
\dim(\mathrm{Col}(A)) + \dim(\mathrm{Null}(A^T)) &= m \\
\dim(\mathrm{Row}(A)) + \dim(\mathrm{Null}(A)) &= n
\end{align}
$$

### (3) 직교 관계 (Orthogonal Complements)
- $\mathrm{Row}(A) \perp \mathrm{Null}(A)$ 
- $\mathrm{Col}(A) \perp \mathrm{Null}(A^T)$
- $\mathrm{Null}(A) = (\mathrm{Row}(A))^\perp$
- $\mathrm{Null}(A^T) = (\mathrm{Col}(A))^\perp$


# rank 
## rank(계수)의 정의
행렬 $A\in\mathbb{R}^{m\times n}$의 **rank**는 다음과 같은 "서로 같은 값"으로 정의/해석된다.

- $\mathrm{rank}(A)=\dim(\mathrm{Col}(A))$ (열공간의 차원)
- $\mathrm{rank}(A)=\dim(\mathrm{Row}(A))$ (행공간의 차원)
- $\mathrm{rank}(A)=$ 피벗(pivot)의 개수
- $\mathrm{rank}(A)=$ 0이 아닌 특이값(singular value)의 개수

>**왜 $\mathrm{rank}(I-P)=n-\mathrm{rank}(P)$ 가 성립하나?**  
>이 등식은 **$P$가 사영행렬(projection matrix)**, 즉 **멱등행렬(idempotent)** 일 때 성립한다.
>
>(가정) $P$가 멱등행렬
>$$
>P^2=P
>$$
>
>1) $I-P$도 멱등행렬이다:
>$$
>(I-P)^2 = I - 2P + P^2 = I - 2P + P = I-P
>$$
>
>2) 멱등행렬의 핵심 성질:  
>멱등행렬 $K$는 고유값이 $0$ 또는 $1$만 가능하므로,
>- $\mathrm{rank}(K)=\#\{\text{고유값이 }1\}$
>- $\mathrm{tr}(K)=\sum \text{고유값}=\#\{\text{고유값이 }1\}$
>
>따라서
>$$
>\mathrm{rank}(K)=\mathrm{tr}(K)
>\quad(\text{멱등행렬에서 성립})
>$$
>
>3) 위 성질을 $P$, $I-P$에 적용하면
>$$
>\mathrm{rank}(I-P)=\mathrm{tr}(I-P)=\mathrm{tr}(I)-\mathrm{tr}(P)=n-\mathrm{tr}(P)=n-\mathrm{rank}(P)
>$$
>
>4) 추가로 $\mathrm{rank}(P)=p+1$이라면
>$$
>\mathrm{rank}(I-P)=n-(p+1)=n-p-1
>$$
>
>> 실무 통계(회귀)에서는 $P$가 "hat matrix"처럼 $X$의 열공간으로의 직교사영인 경우가 많고, 이때 $\mathrm{rank}(P)=\mathrm{rank}(X)$이며 (절편 포함 시) 보통 $p+1$이 된다.

## rank의 중요한 성질 총정리
### (1) 기본 성질
- $0 \le \mathrm{rank}(A) \le \min(m,n)$
- $\mathrm{rank}(A)=\mathrm{rank}(A^T)$
- $A$가 가역(정칙) $n\times n$이면 $\mathrm{rank}(A)=n$

### (2) 랭크-널리티 정리 (Rank–Nullity)

### (3) 곱과 rank
- $\mathrm{rank}(AB)\le \mathrm{rank}(A)$
- $\mathrm{rank}(AB)\le \mathrm{rank}(B)$
- $\mathrm{rank}(AB)\le \min(\mathrm{rank}(A),\mathrm{rank}(B))$
- $A$가 정칙이면 $\mathrm{rank}(AB)=\mathrm{rank}(B)$
- $B$가 정칙이면 $\mathrm{rank}(AB)=\mathrm{rank}(A)$
- $A$가 가역이면 $\mathrm{rank}(AB)=\mathrm{rank}(B)$, $\mathrm{rank}(BA)=\mathrm{rank}(B)$

**증명**:
- 선형변환 관점에서 $AB$의 치역은 $A$의 치역에 포함되므로: $\mathrm{Col}(AB) \subseteq \mathrm{Col}(A)$  
    따라서 $\mathrm{rank}(AB) \le \mathrm{rank}(A)$
- 마찬가지로 $\mathrm{Row}(AB) \subseteq \mathrm{Row}(B)$이므로 $\mathrm{rank}(AB) \le \mathrm{rank}(B)$

- $A$가 정칙($\det A \neq 0$)이면 $\mathrm{rank}(AB)=\mathrm{rank}(B)$
    
    **증명**: 정칙행렬 $A$는 행 소거 과정으로 $I$로 변환 가능하며, 행 소거는 rank를 보존한다. 따라서 $AB$의 rank는 $B$의 rank와 같다.

- $B$가 정칙이면 $\mathrm{rank}(AB)=\mathrm{rank}(A)$
    
    **증명**: 정칙행렬은 열 소거를 통해 열 공간을 보존하므로, $A$의 rank는 불변이다.

**일반적 성질**:

$$\mathrm{rank}(AB) + \mathrm{rank}(BC) \le \mathrm{rank}(B) + \mathrm{rank}(ABC)$$
(Sylvester 부등식의 확장)
- **Sylvester 부등식** (차원 맞을 때):

$$
\mathrm{rank}(AB)\ge \mathrm{rank}(A)+\mathrm{rank}(B)-n
\quad (A\in\mathbb{R}^{m\times n},\,B\in\mathbb{R}^{n\times p})
$$

### (4) 합과 rank (상계)
- $\mathrm{rank}(A+B)\le \mathrm{rank}(A)+\mathrm{rank}(B)$

### (5) 선형변환 관점 (공간 포함관계)
- $\mathrm{Col}(AB)\subseteq \mathrm{Col}(A)$ 이므로 $\mathrm{rank}(AB)\le \mathrm{rank}(A)$
- $\mathrm{Row}(AB)\subseteq \mathrm{Row}(B)$ 이므로 $\mathrm{rank}(AB)\le \mathrm{rank}(B)$

### (6) Gram 행렬 / 정규방정식에 자주 쓰는 성질
- $\mathrm{rank}(A^TA)=\mathrm{rank}(A) = \mathrm{rank}(AA^T)=\mathrm{rank}(A^T)$

**선형방정식의 해의 존재성 (Consistency Condition)**  
선형방정식 $A\beta = b$가 해를 가지기 위한 필요충분조건은:

$$\mathrm{rank}(A) = \mathrm{rank}([A|b])$$

**증명 스케치:**
- $A\beta = b$가 해를 가진다 ⟺ $b \in \mathrm{Col}(A)$
- $b \in \mathrm{Col}(A)$ ⟺ $b$가 $A$의 열벡터들의 선형결합으로 표현됨
- 이는 $A$의 열공간과 $[A|b]$의 열공간이 같음을 의미
- 따라서 $\mathrm{rank}(A) = \mathrm{rank}([A|b])$

**증명** 
 
$$\mathrm{rank}(X) = \mathrm{rank}(X^TX) \le \mathrm{rank}([X^TX | X^Ty]) \le \mathrm{rank}(X^T) \\
\therefore \mathrm{rank}(X^TX) = \mathrm{rank}([X^TX | X^Ty])$$

가 성립하며, 선형대수 기본정리의 일관성 조건을 만족하여 해 $\hat{\beta}$가 존재함이 보장된다.

### (7) 특수행렬에서의 rank

**(a) 멱등행렬 $K^2=K$**
- $\mathrm{rank}(K)=\mathrm{tr}(K)$
- $I-K$도 멱등, $\mathrm{rank}(I-K)=n-\mathrm{rank}(K)$

**(b) 사영행렬(직교사영)**
보통 $P^2=P$이고 $P^T=P$ (대칭)인 경우가 많다.
- $\mathrm{rank}(P)=\dim(\text{사영되는 부분공간})$
- $\ker(P)=\mathrm{Col}(P)^\perp$ (직교사영일 때)
- $\mathrm{rank}(P)+\mathrm{rank}(I-P)=n$

**(c) 블록 대각행렬**

$$
\mathrm{rank}\!\begin{pmatrix}A&0\\0&B\end{pmatrix}
=\mathrm{rank}(A)+\mathrm{rank}(B)
$$

### 열공간의 직교성과 rank

두 행렬 $A,B$의 열공간이 직교한다는 것은 행 수가 같고 $\mathrm{Col}(A)\perp\mathrm{Col}(B) \to A^TB=0$ 임을 뜻한다.

- 수평 결합행렬은 열공간이 직교할 때 $\mathrm{rank}([A\;B])=\mathrm{rank}(A)+\mathrm{rank}(B)$ 를 만족한다. 두 열공간의 교집합이 영공간뿐인 직합이기 때문이다. 일반적으로는 $\mathrm{rank}([A\;B])\leq\mathrm{rank}(A)+\mathrm{rank}(B)$이다.
- 열공간의 직교성만으로는 $\mathrm{rank}(A+B)=\mathrm{rank}(A)+\mathrm{rank}(B)$가 보장되지 않는다. 예를 들어 $A=\begin{pmatrix}1\\0\end{pmatrix}$, $B=\begin{pmatrix}0\\1\end{pmatrix}$이면 열공간은 직교하지만 $\mathrm{rank}(A+B)=1$이고 rank의 합은 $2$이다.
- 다만 $A,B$가 같은 크기의 대칭 정사각행렬이고 열공간이 직교하면
  $$
  \mathrm{rank}(A+B)=\mathrm{rank}(A)+\mathrm{rank}(B)
  $$
  이다. 대칭성으로 $A^TB=0$에서 $AB=BA=0$을 얻는다. 따라서 $\ker(A+B)=\ker(A)\cap\ker(B)$이고, 이 교집합은 $(\mathrm{Col}(A)+\mathrm{Col}(B))^\perp$이다. 열공간들이 직교하므로 그 차원은 $n-\mathrm{rank}(A)-\mathrm{rank}(B)$이며, rank-nullity 정리로 결론을 얻는다.

한편, 곱이 정의되는 크기의 행렬에 대해서는 일반적으로
$$
\mathrm{rank}(AB)\leq\min\{\mathrm{rank}(A),\mathrm{rank}(B)\}
$$
일 뿐이며 $\mathrm{rank}(AB)=\mathrm{rank}(A)\mathrm{rank}(B)$는 성립하지 않는다. 또한 $\mathrm{rank}([A\;B])$는 두 rank의 **곱**이 아니라, 열공간이 직교할 때 두 rank의 **합**이다.

### 연립선형방정식

$A\mathbf x = \mathbf b$.

$A$는 $k \times k$ 행렬. $A$가 정칙행렬이면 $r(A)=k$, 위 방정식에 $A$의 역행렬을 곱해서 $\mathbf x$에 관한 유일한 해(solution)을 구할 수 있다.

만약 $A$가 비정칙행렬($r(A) < k$)이면 $A$의 오른쪽에 $\mathbf b$를 첨가시킨 첨가행렬(augmented matrix)를 $B = [A:\mathbf b]$로 만든다.

1. $r(A) = r(B)$이면 위 방정식의 해는 무한히 많이 존재함
2. $r(A) < r(B)$이면 $\mathbf x$의 해는 존재하지 않음. 
3. $r(A) > r(B)$는 있을 수 없음. $A$의 열들은 $B$ 열들의 부분집합이므로.


### Thm. 

$X\in\mathbb R^{n\times p}$, $\mathbf y\in\mathbb R^n$라고 하자. 증명할 명제는 다음과 같다.

$$
r(X^TX)=r([X^TX:X^T\mathbf y])
\iff
X^T\mathbf y\in\text{Col}(X^TX)
\iff
\exists\boldsymbol\beta\in\mathbb R^p:
X^TX\boldsymbol\beta=X^T\mathbf y.
$$

>**증명**
>
>편의를 위해 다음과 같이 놓는다. $A=X^TX,\quad \mathbf b=X^T\mathbf y.$
>
>그러면 다음 일반 명제를 증명하면 된다.
>
>$$
>r(A)=r([A:\mathbf b])
>\iff
>\mathbf b\in\text{Col}(A)
>\iff
>\exists\boldsymbol\beta:A\boldsymbol\beta=\mathbf b.
>$$
>
>1. 첫 번째 동치관계
>
>먼저 다음을 증명한다. $r(A)=r([A:\mathbf b]) \iff \mathbf b\in\text{Col}(A).$
>
>$A$의 열벡터를 다음과 같이 나타내자. $A=[\mathbf a_1:\mathbf a_2:\cdots:\mathbf a_p].$  
>그러면 $\text{Col}(A) = \text{span}\{\mathbf a_1,\ldots,\mathbf a_p\}$ 이다. 첨가행렬은 $[A:\mathbf b] = [\mathbf a_1:\cdots:\mathbf a_p:\mathbf b]$ 이므로
>
>$\text{Col}([A:\mathbf b]) = \text{span} \{\mathbf a_1,\ldots,\mathbf a_p,\mathbf b\}$ 이다.
>
>**정방향**
>
>다음을 가정하자. $r(A)=r([A:\mathbf b]).$
>
>$A$의 모든 열은 $[A:\mathbf b]$에도 포함되므로 항상 $\text{Col}(A) \subseteq \text{Col}([A:\mathbf b])$ 이다.
>
>한편 rank는 열공간의 차원이므로 가정에 의해 $\dim\text{Col}(A) = \dim\text{Col}([A:\mathbf b])$ 이다.
>
>유한차원 벡터공간 $V,W$에 대하여 $V\subseteq W,\quad \dim V=\dim W$ 이면 $V=W$다. 따라서 $\text{Col}(A) = \text{Col}([A:\mathbf b]).$
>
>$\mathbf b$는 첨가행렬 $[A:\mathbf b]$의 열이므로 $\mathbf b\in\text{Col}([A:\mathbf b]).$ 따라서 $\mathbf b\in\text{Col}(A)$
>
>**역방향**
>
>이번에는 $\mathbf b\in\text{Col}(A)$ 라고 가정하자. 그러면 어떤 스칼라 $c_1,\ldots,c_p$가 존재하여 $\mathbf b = c_1\mathbf a_1+\cdots+c_p\mathbf a_p$ 이다. 따라서 $\mathbf b$를 $A$에 새로운 열로 추가해도 열공간이 커지지 않는다. $\text{Col}([A:\mathbf b]) = \text{Col}(A).$
>
>그러므로 두 열공간의 차원이 같고, $r([A:\mathbf b])=r(A)$ 이다.
>
>결론적으로
>
>$$
>r(A)=r([A:\mathbf b]) \iff \mathbf b\in\text{Col}(A)
>$$
>
>---
>2. 두 번째 동치관계
>
>다음 명제를 증명한다. $\mathbf b\in\text{Col}(A) \iff \exists\boldsymbol\beta:A\boldsymbol\beta=\mathbf b.$
>
>열공간의 정의에 의해 $\mathbf b\in\text{Col}(A)$ 라는 것은 $\mathbf b$가 $A$의 열벡터들의 선형결합이라는 뜻이다. 즉, 어떤 $\beta_1,\ldots,\beta_p$가 존재하여 $\mathbf b = \beta_1\mathbf a_1+\cdots+\beta_p\mathbf a_p$ 가 성립한다.
>
>다음과 같이 놓으면
>
>$$
>\boldsymbol\beta =
>\begin{pmatrix}
>\beta_1\\
>\vdots\\
>\beta_p
>\end{pmatrix},
>$$
>
>행렬곱의 정의에 의해 $A\boldsymbol\beta = \beta_1\mathbf a_1+\cdots+\beta_p\mathbf a_p.$ 따라서 $\mathbf b\in\text{Col}(A) \iff \exists\boldsymbol\beta:A\boldsymbol\beta=\mathbf b$ 이다.  
>이는 열공간의 정의를 행렬방정식으로 표현한 것이다.
>
>---
>3. 원래 행렬을 대입
>
>$A=X^TX$, $\mathbf b=X^T\mathbf y$를 대입하면 $r(X^TX)=r([X^TX:X^T\mathbf y]) \iff X^T\mathbf y\in\text{Col}(X^TX)$ 이다.  
>
>또한 $X^T\mathbf y\in\text{Col}(X^TX) \iff \exists\boldsymbol\beta:
>X^TX\boldsymbol\beta=X^T\mathbf y$ 이다.
>
>따라서
>
>$$
>\boxed{
>r(X^TX)=r([X^TX:X^T\mathbf y])
>\iff X^T\mathbf y\in\text{Col}(X^TX)
>\iff \exists\boldsymbol\beta: X^TX\boldsymbol\beta=X^T\mathbf y
>}
>$$

### Thm. 정규방정식의 계수는 언제나 존재
다음과 같은 $\beta$에 관한 연립선형방정식

$X^TX\beta = X^Ty$는 언제나 이를 만족시키는 $\beta$해를 갖는다.

>**증명**
>
>$\text{rank}(AB) \leq \text{rank}(A)$이고 $\mathrm{rank}(A^TA)=\mathrm>{rank}(A) = \mathrm{rank}(AA^T)=\mathrm{rank}(A^T)$로 보인다.
>
>$$r(X^T) = r(X^TX) \leq r(X^TX : X^Ty) = r[X^T(X:y)] \leq r(X^T)$$
>
>식의 좌우가 같으므로, $r(X^TX) = r(X^TX : X^Ty)$.  
> 따라서 연립선형방정식의 해는 존재한다.


## 연습문제

1. $A,B$의 열공간이 같으면 $r(A)=r(B)$임을 보이고, 역이 성립하지 않는 반례를 제시하라.
2. $A\in\mathbb R^{m\times n}$에 대해 $A^TA$의 가역성이 $A$의 단사성과 동치임을 보이라.

### 기존 연습문제 1

1. 차수가 $n$ 이하인 다항식 공간 $P_n$과 차수가 $n+1$ 이하인 다항식 공간 $P_{n+1}$에 대해
   사상 $L: P_n\to P_{n+1}$을
   $L(p(x))=xp(x)$로 정의했을 때 선형사상임을 보이라.

2. 차수가 3 이하인 다항식 공간 $P_3$와
   $2\times 2$ 행렬의 집합 $M_{2\times 2}(\mathbb{R})$의
   선형사상
   $L_1: P_3\to \mathbb{R}^4$,
   $L_2: M_{2\times 2}(\mathbb{R})\to \mathbb{R}^4$
   을 각각 좌표사상으로 구체적으로 정의하고 동형사상임을 증명하라.

3. 벡터공간 $V$의 기저
   $B_V=\{v_1,v_2,v_3\}$에 대해
   자기사상 $L:V\to V$가

   $$
   [L]_{B_V}^{B_V}=
   \begin{pmatrix}
   3 & 4 & 7 \\
   -3 & 4 & 7 \\
   -3 & 4 & 7
   \end{pmatrix}
   $$

   을 만족할 때
   $V$의 기저 $B_V'=\{v_1,\ v_1+v_2,\ v_1+v_2+v_3 \}$에 대한
   $[L]_{B_V'}^{B_V'}$를 구하라.

4. 행렬
   $$
   M=
   \begin{pmatrix}
   1 & 2 & 0 & 4 & 5 & -3 \\
   -1 & -2 & 3 & -4 & 5 & 3 \\
   0 & 0 & 3 & 0 & 4 & 1
   \end{pmatrix}
   $$
   에 대해 Rank–Nullity 정리 성립함을 보이라.

### 기존 연습문제 2

1. 가우스 소거법 또는 역행렬을 이용해 다음 연립일차방정식의 해를 구하라.  
    (1)
    $$
    \begin{cases}
    2x + 4y - 3z = 5 \\
    x + y + 2z = 6 \\
    3x + 2y + 4z = 9
    \end{cases}
    $$

    (2)
    $$
    \begin{cases}
    2x + 3y - 6z = 10 \\
    x + 2y + 3z = 15
    \end{cases}
    $$

## 원본 내용 대응

- 본 장의 통합 범위: 기존 노트 01의 행렬·연립방정식·대칭/반대칭·기저벡터, 04의 선형사상·차원정리·모든 계수 관계. 반복된 정의는 하나로 정리하고 가정·계산·증명·반례·기존 연습문제는 주제에 맞게 재배치하였다.

## 참고문헌

- Axler, *Linear Algebra Done Right*, 4판, 3장; Strang, MIT 18.06, 1–15강. [MIT 강의](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/).
