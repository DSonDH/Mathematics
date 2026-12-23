# 04. 내적공간, 직교분해와 정사영

01에서 벡터공간과 기저를, 02에서 선형사상의 핵·상과 계수를 정의하였다. 이 장에서는 내적을 추가하여 두 방향의 직교성을 정의하고, 관측벡터를 부분공간 성분과 그에 수직인 잔차로 분해한다. 이 분해로 최소제곱해의 존재와 유일성을 설명한다.

$F=\mathbb R$ 또는 $\mathbb C$이다. 벡터는 열벡터로 쓴다. 행렬의 켤레전치는 $A^*=\overline A^{\,T}$로, 추상 선형사상의 수반은 $T^\dagger$로 표시한다. 별도 언급이 없으면 유한차원이며, 좌표공간에는 표준내적을 준다.

## 4.1. 내적, 노름과 거리

### 4.1.1. 공리와 예

**정의 4.1.** 내적은 함수 $\langle\cdot,\cdot\rangle:V\times V\to F$로서 모든 $u,v,w\in V$와 $a,b\in F$에 대해 다음을 만족한다.

1. $\langle u,av+bw\rangle=a\langle u,v\rangle+b\langle u,w\rangle$.
2. $\langle u,v\rangle=\overline{\langle v,u\rangle}$.
3. $\langle v,v\rangle\ge 0$이며 $\langle v,v\rangle=0\iff v=0$이다.

두 번째 인수에 선형인 규약을 쓴다. 켤레대칭과 두 번째 인수의 선형성으로 $\langle au+bw,v\rangle=\bar a\langle u,v\rangle+\bar b\langle w,v\rangle$를 얻는다. 켤레대칭에 의해 $\langle v,v\rangle$는 실수다. $v\ne0$인 복소공간에서 두 인수 모두에 선형이라고 가정하면 $\langle iv,iv\rangle=-\langle v,v\rangle<0$이 되어 공리 3과 모순이다.

- $F^n$의 표준내적은 $\langle u,v\rangle=u^*v=\sum_i\bar u_iv_i$이다. 특히 $\langle v,v\rangle=\sum_i|v_i|^2$이다.
- $G=G^*$이고 모든 $v\ne0$에 대해 $v^*Gv>0$이면 $\langle u,v\rangle_G=u^*Gv$도 내적이다. 실제로 $\overline{v^*Gu}=u^*G^*v=u^*Gv$이고 선형성은 행렬곱에서 따른다.
- $F^{m\times n}$에서 $\langle A,B\rangle_{\mathrm F}=\text{tr}(A^*B)=\sum_{i,j}\bar a_{ij}b_{ij}$이다. 행렬을 성분 목록으로 읽으면 표준내적과 같은 식이다.
- $a<b$일 때 $C([a,b],F)$에서 $\langle f,g\rangle=\int_a^b\overline{f(t)}g(t)\,dt$이다. $f(t_0)\ne0$이면 연속성에 의해 $t_0$ 근방과 $[a,b]$의 교집합에서 $|f|^2$가 양의 상수 이상이므로 $\int_a^b|f|^2>0$이다. 이 예는 무한차원이다.

**예제 4.1.** $\mathbb R^2$에서 $u=(1,1)^T$, $v=(1,-1)^T$라 하면 $u^Tv=0$이다. 한편 $G=\text{diag}(2,1)$이면 $u^TGv=2-1=1$이다. 같은 벡터공간에서 직교 여부는 선택한 내적에 따라 달라진다.

### 4.1.2. Cauchy–Schwarz 부등식과 내적이 유도하는 노름

**정리 4.1 (Cauchy–Schwarz 부등식).** $N(v)=\sqrt{\langle v,v\rangle}$라 하자. 임의의 $u,v\in V$에 대해

$$
|\langle u,v\rangle|\le N(u)N(v)
$$

이다. 등호가 성립할 필요충분조건은 벡터 목록 $(u,v)$가 선형종속인 것이다.

**증명.** $u=0$이면 부등식의 양변이 모두 $0$이고 $(u,v)$는 선형종속이다. 따라서 이하에서는 $u\ne0$이라 가정한다.

$r=v-cu$가 $u$에 직교하도록 $c$를 정한다. 내적의 두 번째 인수에 대한 선형성에 의해 $\langle u,r\rangle=\langle u,v\rangle-c\langle u,u\rangle.$  
따라서 $c=\langle u,v\rangle/\langle u,u\rangle$로 두면 $\langle u,r\rangle=0$이다. 켤레대칭성으로 $\langle r,u\rangle=0$도 성립하므로, $v=cu+r$의 내적을 전개하면 두 교차항이 사라진다. 따라서

$$
N(v)^2
=|c|^2N(u)^2+N(r)^2
=\frac{|\langle u,v\rangle|^2}{N(u)^2}+N(r)^2.
$$

이를 정리하면

$$
N(u)^2N(v)^2-|\langle u,v\rangle|^2
=N(u)^2N(r)^2\ge0
$$

이다. 양변의 크기를 비교하고 음이 아닌 제곱근을 취하면 부등식을 얻는다.

**필요성.** 등호가 성립하면 위 식의 우변이 $0$이다. $N(u)>0$이므로 $N(r)=0$이고, 내적의 양의 정부호성에 의해 $r=0$이다. 따라서 $v=cu$이므로 $(u,v)$는 선형종속이다.

**충분성.** $(u,v)$가 선형종속이고 $u\ne0$이므로 $v=au$인 스칼라 $a$가 존재한다. 이때 $\langle u,v\rangle=aN(u)^2$이고 $N(v)=|a|N(u)$이므로 $|\langle u,v\rangle|=|a|N(u)^2=N(u)N(v)$ 이다. $\square$

**정의 4.2.** 노름은 함수 $\|\cdot\|:V\to[0,\infty)$로서 $\|v\|=0\iff v=0$, $\|av\|=|a|\|v\|$, $\|u+v\|\le\|u\|+\|v\|$를 만족한다. 내적으로부터 얻은 $N$은 공리 3과 $N(av)^2=|a|^2N(v)^2$에 의해 앞의 두 조건을 만족한다. 세 번째 조건은
$$
N(u+v)^2=N(u)^2+2\text{Re}\langle u,v\rangle+N(v)^2
\le (N(u)+N(v))^2
$$
에서 나온다. 따라서 이제 $N(v)$를 $\|v\|$로 쓴다. 이 노름에서 $d(u,v)=\|u-v\|$는 거리다. 거리의 대칭성은 $\|-(u-v)\|=\|u-v\|$에서, 삼각부등식은 $u-w=(u-v)+(v-w)$에서 따른다.

### 4.1.3. 평행사변형 법칙과 편극 항등식

내적이 유도하는 노름은 두 제곱을 전개하면 다음을 만족한다.

$$\|u+v\|^2+\|u-v\|^2=2\|u\|^2+2\|v\|^2.$$

$\mathbb R^2$에서 $\|(x_1,x_2)^T\|_1=|x_1|+|x_2|$는 스칼라 절댓값의 삼각부등식에 의해 노름이다. 그러나 $u=e_1=(1,0)^T$, $v=e_2=(0,1)^T$를 대입하면

$$
\|u+v\|_1=\|(1,1)^T\|_1=2,\qquad
\|u-v\|_1=\|(1,-1)^T\|_1=2,
$$

이므로 왼쪽은 $2^2+2^2=8$이다. 한편 $\|u\|_1=\|v\|_1=1$이므로 오른쪽은 $2\cdot1^2+2\cdot1^2=4$이다. 따라서 평행사변형 법칙이 성립하지 않으므로 $\|\cdot\|_1$을 유도하는 내적은 존재하지 않는다.

**정리 4.2 (편극 항등식).** $V$를 실수 또는 복소수 내적공간이라 하고, 내적은 두 번째 인수에 대해 선형이라고 하자. $\|\cdot\|$는 이 내적이 유도하는 노름이다. 즉, 모든 $w\in V$에 대해

$$
\|w\|=\sqrt{\langle w,w\rangle}, \qquad\|w\|^2=\langle w,w\rangle
$$

이다. $\Delta(u,v)=\|u+v\|^2-\|u-v\|^2$로 두면

$$
\langle u,v\rangle=
\begin{cases}
\dfrac{\Delta(u,v)}4, & V\text{가 실수 내적공간일 때} \\
\dfrac{\Delta(u,v)-i\Delta(u,iv)}4, & V\text{가 복소수 내적공간일 때}.
\end{cases}
$$

**증명.** 노름의 정의에 $w=u+v$와 $w=u-v$를 각각 대입한 뒤 내적을 전개하면

$$
\begin{aligned}
\|u+v\|^2
&=\langle u+v,u+v\rangle\\
&=\langle u,u\rangle+\langle v,v\rangle
+\langle u,v\rangle+\langle v,u\rangle,\\
\|u-v\|^2
&=\langle u-v,u-v\rangle\\
&=\langle u,u\rangle+\langle v,v\rangle
-\langle u,v\rangle-\langle v,u\rangle.
\end{aligned}
$$

두 식을 빼면 $\langle u,u\rangle$와 $\langle v,v\rangle$는 소거되고, 부호가 반대였던 두 교차항은 각각 두 배가 된다. 여기에 켤레대칭성 $\langle v,u\rangle=\overline{\langle u,v\rangle}$을 적용하면

$$
\Delta(u,v)
=2\bigl(\langle u,v\rangle+\overline{\langle u,v\rangle}\bigr)
=4\text{Re}\langle u,v\rangle
$$

이다.

실수 내적에서는 $\text{Re}\langle u,v\rangle=\langle u,v\rangle$이므로 첫 번째 공식이 성립한다.

복소 내적에서는 같은 계산을 $(u,iv)$에 적용해 허수부를 구한다. 두 번째 인수에 대한 선형성으로 $\langle u,iv\rangle=i\langle u,v\rangle$이고, $z=a+ib$이면 $iz=-b+ia$이므로 $\text{Re}(iz)=-\text{Im}z$이다. 따라서

$$
\Delta(u,iv)
=4\text{Re}\langle u,iv\rangle
=-4\text{Im}\langle u,v\rangle.
$$

이제 실수부와 허수부를 합치면

$$
\langle u,v\rangle
=\frac{\Delta(u,v)}4
+i\left(-\frac{\Delta(u,iv)}4\right)
=\frac{\Delta(u,v)-i\Delta(u,iv)}4.
\qquad\square
$$

편극 항등식의 우변은 벡터들의 노름만으로 계산된다. 따라서 **어떤 노름이 내적에서 유도된다면, 그 노름을 유도하는 내적은 유일하다.**

## 4.2. 유클리드 공간의 기하

$\mathbb R^n$의 두 비영벡터에 대해 $\theta=\arccos(u^Tv/(\|u\|\|v\|))\in[0,\pi]$이다. Cauchy–Schwarz 부등식이 $\arccos$의 입력 범위를 보장한다. $v\ne0$이고 $q=v/\|v\|$이면 $q^Tu$는 $q$ 방향의 부호 있는 스칼라 성분이다. 이에 대응하는 벡터는 $q(q^Tu)=v(v^Tu)/(v^Tv)$이며, $q^T(u-q(q^Tu))=0$이다. 복소공간에서도 벡터 성분 공식 $q\langle q,u\rangle$은 성립한다.

**정리 4.3 (넓이와 부피).** 실수에서 $u,v$가 만드는 평행사변형의 넓이 제곱은

$$
\|u\|^2\|v\|^2-(u^Tv)^2
=\det\begin{pmatrix}u^Tu&u^Tv\\v^Tu&v^Tv\end{pmatrix}.
$$

$u\ne0$일 때 밑변 길이는 $\|u\|$, 높이는 $\|v-u(u^Tv)/(u^Tu)\|$이다. 4.1절의 직교 성분 제곱합을 대입하면 식을 얻는다. $u=0$이면 양변이 0이다.

$\mathbb R^3$에서

$$u\times v=(u_2v_3-u_3v_2,\ u_3v_1-u_1v_3,\ u_1v_2-u_2v_1)^T$$

이다. $u^T(u\times v)$를 전개하면 $u_1u_2v_3-u_1u_3v_2+u_2u_3v_1-u_2u_1v_3+u_3u_1v_2-u_3u_2v_1=0$이다. 반교환성으로 $v^T(u\times v)=0$도 얻는다. 또한

$$
\sum_{i<j}(u_iv_j-u_jv_i)^2
=\sum_{i\ne j}u_i^2v_j^2-2\sum_{i<j}u_iu_jv_iv_j
=\|u\|^2\|v\|^2-(u^Tv)^2.
$$

따라서 외적의 크기가 넓이다. $u\times v\ne0$이면 세 번째 벡터 $w$의 밑면에 수직인 높이는 $|(u\times v)^Tw|/\|u\times v\|$이므로 평행육면체의 부피는 $|(u\times v)^Tw|=|\det[u\ v\ w]|$이다. $u\times v=0$이면 두 값 모두 0이다. 외적은 성분식에서 쌍선형이고, $(e_1\times e_1)\times e_2=0$과 $e_1\times(e_1\times e_2)=-e_2$에서 결합법칙이 성립하지 않음을 확인한다. 일반 차원의 관련 연산으로 외대수의 쐐기곱 $u\wedge v=\sum_{i<j}(u_iv_j-u_jv_i)e_i\wedge e_j$가 있다.

**예제 4.2 (직선과 평면).**  
직선 $p+td$에서 $d\ne0$이며, 비공선인 세 점 $a,b,c$를 지나는 평면은 $a+\text{span}(b-a,c-a)$이다. $n=(b-a)\times(c-a)\ne0$이면 두 방향벡터가 $n^\perp$를 생성하므로 평면의 방정식은 $n^T(x-a)=0$이다. 직선을 대입하면 $n^T(p-a)+t n^Td=0$이다. 

$n^Td\ne0$이면 $t=-n^T(p-a)/(n^Td)$에서 한 번 만난다.  
$n^Td=0$일 때에는 $n^T(p-a)=0$이면 직선 전체가 포함되고, 그 값이 0이 아니면 교점이 없다.  

예를 들어 $p=(-1,-1,0)^T$, $d=(3,1,1)^T$, $a=(1,-1,0)^T$, $b=(1,2,0)^T$, $c=(0,0,2)^T$이면 $n=(6,0,3)^T$이다. $n^T(p-a)=-12$, $n^Td=21$이므로 $t=4/7$, 교점은 $(5/7,-3/7,4/7)^T$이다. 

$p+\text{span}(d)$나 $a+\text{span}(b-a,c-a)$와 같이 부분공간을 평행이동한 집합을 아핀공간이라 한다.

## 4.3. 정규직교기저와 QR 분해

두 벡터 $v,w$에 대해 $v\perp w$는 $\langle v,w\rangle=0$이라는 뜻이다. 벡터 목록 $(q_1,\ldots,q_k)$에서 모든 $i\ne j$에 대해 $\langle q_i,q_j\rangle=0$이면 직교 목록이라 한다. 여기에 모든 $i$에 대해 $\|q_i\|=1$이면 정규직교 목록이라 한다.

[명제.]  
직교 목록 $(q_1,\ldots,q_k)$의 각 벡터가 영벡터가 아니면 이 목록은 선형독립이다.

[증명.]  
$\sum_{j=1}^k a_jq_j=0$이라 하자. 임의의 $i$를 고정하고 양변에 $\langle q_i,\cdot\rangle$를 적용한다. 내적은 두 번째 인수에 선형이고, $j\ne i$인 항은 직교성에 의해 모두 $0$이므로

$$
0=\left\langle q_i,\sum_{j=1}^k a_jq_j\right\rangle
=\sum_{j=1}^k a_j\langle q_i,q_j\rangle
=a_i\langle q_i,q_i\rangle
=a_i\|q_i\|^2.
$$

$q_i\ne0$이므로 $\|q_i\|^2>0$이고, 따라서 $a_i=0$이다. 모든 $i$에 대해 성립하므로 이 목록은 선형독립이다. $\square$

따라서 정규직교 목록이 $V$를 생성하면 $V$의 정규직교기저다. $\dim V=n$이면 정규직교벡터 $n$개는 이미 선형독립이므로 자동으로 $V$의 기저를 이룬다.

해당 공간을 생성하면 기저가 된다. 예를 들어 $(e_1,e_2)$는 $\mathbb R^3$에서 정규직교 목록이며, $\text{span}(e_1,e_2)$의 기저다. $(2e_1,3e_2)$는 $\mathbb R^2$의 직교기저이며, $(e_1,(e_1+e_2)/\sqrt2)$는 각각 단위길이인 비직교기저다.

TODO: 내적의 정의, norm의 정의, 그람슈미트 원리 설명

**정리 4.4 (Gram–Schmidt 정규직교화).** 내적공간 $V$에서 $v_1,\dots,v_k$가 선형독립이라고 하자. 내적은 두 번째 인수에 대해 선형이라고 가정한다. 다음 식으로 $q_1,\dots,q_k$를 순서대로 정의한다.

$$
w_i=v_i-\sum_{j=1}^{i-1}q_j\langle q_j,v_i\rangle, \qquad q_i=\frac{w_i}{\|w_i\|}.
$$

그러면 모든 단계에서 $w_i\ne0$이므로 $q_i$가 정의된다. 또한 각 $i$에 대해 $(q_1,\dots,q_i)$는 $\text{span}(v_1,\dots,v_i)$의 정규직교기저다.

**증명.** $i$에 대한 귀납법을 사용한다. 첫 단계에서는 합이 비어 있으므로 $w_1=v_1$이다. 선형독립성에 의해 $v_1\ne0$이므로 $q_1=v_1/\|v_1\|$을 정의할 수 있다. $q_1$의 노름은 $1$이고, $v_1$과 $q_1$은 서로의 비영 스칼라배이므로 같은 공간을 생성한다.

이제 $i\ge2$라 하고, $(q_1,\dots,q_{i-1})$가 다음 공간의 정규직교기저라고 가정한다.

$$
W_{i-1}
=\text{span}(v_1,\dots,v_{i-1})
=\text{span}(q_1,\dots,q_{i-1}).
$$

**1. 기존 생성공간에 속하는 성분을 구한다.** $v_i$에서 $W_{i-1}$에 속하는 벡터 $p_i$를 빼서, 남은 벡터 $w_i=v_i-p_i$가 $W_{i-1}$ 전체에 직교하도록 하려 한다. $p_i\in W_{i-1}$이므로 $p_i=\sum_{j=1}^{i-1}c_jq_j$로 쓸 수 있다. 각 $\ell<i$에 대해 정규직교성을 사용하면

$$
\begin{aligned}
\langle q_\ell,v_i-p_i\rangle
&=\langle q_\ell,v_i\rangle
-\sum_{j=1}^{i-1}c_j\langle q_\ell,q_j\rangle\\
&=\langle q_\ell,v_i\rangle-c_\ell.
\end{aligned}
$$

마지막 줄에서 $j\ne\ell$인 항은 내적이 $0$이어서 사라지고, $j=\ell$인 항은 $\langle q_\ell,q_\ell\rangle=1$이어서 $c_\ell$만 남는다. 따라서 $c_\ell=\langle q_\ell,v_i\rangle$로 택하면 $w_i$는 모든 $q_\ell$에 직교한다. 그 결과 $w_i$는 이들이 생성하는 $W_{i-1}$ 전체에 직교한다. 즉,

$$
v_i
=\underbrace{\sum_{j=1}^{i-1}q_j\langle q_j,v_i\rangle}_{p_i\in W_{i-1}}
+\underbrace{w_i}_{w_i\perp W_{i-1}}.
$$

여기서 $\langle q_j,v_i\rangle$는 $p_i$의 $q_j$ 방향 좌표이고, $q_j\langle q_j,v_i\rangle$는 그 좌표에 해당하는 벡터 성분이다.

**2. 남은 벡터를 정규화한다.** 만약 $w_i=0$이면 $v_i=p_i\in W_{i-1}$이다. 귀납가정에 의해 $W_{i-1}=\text{span}(v_1,\dots,v_{i-1})$이므로, 이는 $v_i$가 앞선 $v_j$들의 선형결합이라는 뜻이다. 입력 목록의 선형독립성에 모순이므로 $w_i\ne0$이다. 따라서 $q_i=w_i/\|w_i\|$가 정의된다. $q_i$는 노름이 $1$이고 $w_i$와 같은 방향에 있으므로, 앞선 모든 $q_j$와 직교한다.

**3. 생성공간이 보존됨을 확인한다.** $p_i\in W_{i-1}$이므로 $q_i=(v_i-p_i)/\|w_i\|$는 $W_{i-1}$의 벡터들과 $v_i$의 선형결합이다. 따라서

$$
\text{span}(q_1,\dots,q_i)
\subseteq \text{span}(v_1,\dots,v_i).
$$

반대로 $v_1,\dots,v_{i-1}$은 귀납가정에 의해 이미 $\text{span}(q_1,\dots,q_{i-1})$에 속한다. 마지막 벡터도 $v_i=p_i+\|w_i\|q_i$로 쓸 수 있으므로 $\text{span}(q_1,\dots,q_i)$에 속한다. 따라서 반대 포함관계도 성립한다. 이로써 $i$번째 단계의 정규직교성과 생성공간의 등식이 모두 증명된다. $\square$

종속인 입력에서는 $w_i=0$인 단계를 건너뛴다. 그때도 $v_i$가 이미 얻은 벡터들의 생성공간에 속하므로 생성공간은 보존된다. 이 절차 또는 기존 정규직교 목록을 기저로 확장한 뒤 Gram–Schmidt를 적용하는 절차로, 유한차원 공간의 정규직교기저를 만들거나 확장할 수 있다. 기존 정규직교벡터들은 먼저 처리하면 그대로 얻어진다.

정규직교기저 $(q_j)_{j=1}^n$에서 $v=\sum_j c_jq_j$이면 $\langle q_i,v\rangle=c_i$이다. 따라서
$$v=\sum_jq_j\langle q_j,v\rangle,\qquad \|v\|^2=\sum_j|\langle q_j,v\rangle|^2.$$
두 번째 식은 직교 교차항을 모두 소거한 Parseval 항등식이다.

### 4.3.1. 행렬 표현과 계산 예제

$A=[v_1\ \cdots\ v_k]\in F^{m\times k}$의 열이 독립이면 $Q=[q_1\ \cdots\ q_k]$, $R=(r_{ji})\in F^{k\times k}$로 놓아

$$
A=QR,\qquad Q^*Q=I_k,\qquad
r_{ji}=\begin{cases}\langle q_j,v_i\rangle&j\le i,\\0&j>i,\end{cases}
\qquad r_{ii}=\|w_i\|>0.
$$

$j>i$이면 $v_i\in\text{span}(q_1,\dots,q_i)$이고 $q_j$는 이 공간에 직교한다. 따라서 실제로 $R=Q^*A$이며 상삼각이다.

**예제 4.3.** $v_1=(1,0,1)^T$, $v_2=(1,1,0)^T$, $v_3=(0,1,1)^T$를 사용한다.

$$
\begin{aligned}
w_1&=(1,0,1)^T,& q_1&=(1,0,1)^T/\sqrt2,\\
w_2&=v_2-\tfrac12(1,0,1)^T=(1,2,-1)^T/2,&q_2&=(1,2,-1)^T/\sqrt6,\\
w_3&=v_3-\tfrac12(1,0,1)^T-\tfrac16(1,2,-1)^T
=\tfrac23(-1,1,1)^T,&q_3&=(-1,1,1)^T/\sqrt3.
\end{aligned}
$$

세 번째 단계에서 $q_1^Tv_3=1/\sqrt2$, $q_2^Tv_3=1/\sqrt6$이다. $w_1,w_2,w_3$가 모두 비영이므로 생성공간의 차원이 단계마다 하나씩 증가한다. 결과는

$$
Q=\begin{pmatrix}1/\sqrt2&1/\sqrt6&-1/\sqrt3\\0&2/\sqrt6&1/\sqrt3\\1/\sqrt2&-1/\sqrt6&1/\sqrt3\end{pmatrix},\qquad
R=\begin{pmatrix}\sqrt2&1/\sqrt2&1/\sqrt2\\0&\sqrt{3/2}&1/\sqrt6\\0&0&2/\sqrt3\end{pmatrix}.
$$

예를 들어 $QR$의 셋째 열은 $(1,0,1)^T/2+(1,2,-1)^T/6+2(-1,1,1)^T/3=(0,1,1)^T$이다.

$Q\in F^{m\times k}$에서 $(Q^*Q)_{ij}$는 $i,j$열의 내적이다. 따라서 $Q^*Q=I_k$는 열이 정규직교라는 뜻이며 $m\ge k$이다. $QQ^*=I_m$은 행이 정규직교라는 뜻이며 $k\ge m$이다. 예를 들어 $Q=(1,0)^T$이면 $Q^*Q=1$과 $QQ^*=\text{diag}(1,0)$이다. 정사각에서는 한 식이 성립하면 $Q^{-1}=Q^*$이고 다른 식도 성립한다. 이러한 실수 행렬을 직교행렬, 복소 행렬을 유니터리행렬이라 한다. $Q^*Q=I$이면 $(Qu)^*(Qv)=u^*v$이다.

### 4.3.2. Helmert 행렬, Givens 회전과 Householder 반사

**Helmert 행렬.** 첫 행은 $\mathbf1_n^T/\sqrt n$이고, $k+1$행은 $(\underbrace{1,\dots,1}_{k},-k,0,\dots,0)/\sqrt{k(k+1)}$이다. 대비행은 성분 합이 0이고 제곱합이 $(k+k^2)/(k(k+1))=1$이다. 서로 다른 대비행에서 긴 행은 짧은 행의 지지집합 위에서 상수이므로 내적은 짧은 행의 성분 합의 상수배인 0이다. 예를 들어 $n=3$일 때 변환 결과는

$$Hx=\left(\frac{x_1+x_2+x_3}{\sqrt3},\ \frac{x_1-x_2}{\sqrt2},\ \frac{x_1+x_2-2x_3}{\sqrt6}\right)^T.$$

첫 좌표는 $\sqrt3$에 표본평균을 곱한 값이며, 나머지 두 좌표는 상수벡터에 직교하는 대비다.

**Givens 회전.** 실수에서 두 좌표만 $\begin{pmatrix}c&-s\\s&c\end{pmatrix}$로 바꾸고 나머지는 고정한다. $c^2+s^2=1$이면 이 블록의 전치와 원래 블록의 곱이 항등이다. $(a,b)\ne(0,0)$에서 $r=\sqrt{a^2+b^2}$, $c=a/r$, $s=-b/r$로 잡으면 $(ca-sb,sa+cb)=(r,0)$이다. 예를 들어 $(a,b)=(3,4)$이면 $(c,s)=(3/5,-4/5)$이다. 둘 다 0이면 항등변환을 쓸 수 있다.

**Householder 반사.** 단위벡터 $v$에 대해 $H=I-2vv^*$는 $H^*=H$, $H^2=I-4vv^*+4v(v^*v)v^*=I$를 만족한다. $Hv=-v$이고 $w\perp v$이면 $Hw=w$이다. 실수 $x\ne0$에 대해 $\alpha=-\|x\|$ ($x_1\ge0$), $\alpha=\|x\|$ ($x_1<0$)로 두고 $u=x-\alpha e_1$로 놓으면 $u\ne0$이다. $u^Tx=\|x\|^2-\alpha x_1$과 $u^Tu=2(\|x\|^2-\alpha x_1)$이므로 $v=u/\|u\|$로 만든 반사에서

$$Hx=x-2u\frac{u^Tx}{u^Tu}=x-u=\alpha e_1.$$

이 부호 선택에서 $|u_1|=|x_1|+\|x\|$이므로 첫 좌표를 계산할 때 크기가 비슷한 두 수를 빼는 상황을 피한다.

> TMI: (고유값, 고유벡터 관련) 컴퓨터로 고윳값 계산하는 알고리즘인 야코비법, QR법이란게 있다.

## 4.4. 직교여공간, Riesz 표현과 수반

### 4.4.1. 직교직합 (orthogonal direct sum)

**정리 4.5.** 부분공간 $W\le V$에 대해

$$W^\perp=\{x\in V:\langle w,x\rangle=0\text{ for all }w\in W\}$$

는 부분공간이며, $V=W\oplus_\perp W^\perp$, $\dim W^\perp=\dim V-\dim W$, $(W^\perp)^\perp=W$이다.

**증명.** 영벡터가 포함되고 $\langle w,ax+by\rangle=a\langle w,x\rangle+b\langle w,y\rangle=0$이므로 부분공간이다. $W$의 정규직교기저 $(q_1,\dots,q_k)$를 $V$의 정규직교기저 $(q_1,\dots,q_n)$으로 확장한다. $x=\sum_i c_iq_i$일 때 $x\in W^\perp$인 조건은 $c_i=\langle q_i,x\rangle=0$ ($i\le k$)인 것과 동치다. 따라서 $W^\perp=\text{span}(q_{k+1},\dots,q_n)$이다. 이 기저 분할로 정리의 세 결론이 모두 성립한다. $k=0$ 또는 $k=n$에서는 빈 합을 0으로 해석한다. $\square$

$x\in W\cap W^\perp$면 $\langle x,x\rangle=0$이므로 $x=0$이다. 일반적으로 부분공간 $W_1,\dots,W_k$가 서로 직교하면 $w_i\in W_i$에 대해 $\|\sum_iw_i\|^2=\sum_i\|w_i\|^2$이다. 따라서 합이 0일 때 각 $w_i=0$이고 합은 직합이다. 

이는 각 벡터의 분해가 유일함을 뜻하므로 이 합은 직합이며, 부분공간들이 서로 직교하므로 직교직합이다.

직합의 조건은 각 벡터의 분해가 유일하다는 것이다. 예를 들어 $\mathbb R^2$에서 $(x,y)=(x-y)e_1+y(e_1+e_2)$ 이다. 둘째 좌표가 $e_1+e_2$의 계수 $y$를 결정하고, 첫째 좌표가 $e_1$의 계수 $x-y$를 결정하므로 이 분해는 유일하다. 따라서 $\mathbb R^2=\text{span}(e_1)\oplus\text{span}(e_1+e_2)$이다. 이 직합은 $\langle e_1,e_1+e_2\rangle=1$이므로 직교직합이 아니다.

### 4.4.2. 선형범함수와 수반사상

**정리 4.6 (유한차원 Riesz 표현정리 (리즈 표현정리)).** 모든 선형범함수 $f:V\to F$에 대해 $f(x)=\langle z,x\rangle$를 만족하는 $z\in V$가 유일하게 존재한다.

**증명.** 정규직교기저 $(q_i)$에서 $z=\sum_i\overline{f(q_i)}q_i$로 정의하면 $\langle z,q_i\rangle=f(q_i)$이다. 임의의 $x=\sum_i x_iq_i$에 대해 $\langle z,x\rangle=\sum_i x_if(q_i)=f(x)$이다. 두 표현벡터 $z,z'$가 같은 범함수를 나타내면 $\langle z-z',x\rangle=0$이 모든 $x$에 대해 성립한다. $x=z-z'$를 넣으면 $z=z'$이다. $\square$

예를 들어 $\mathbb C^2$에서 $f(x)=ix_1+(2-i)x_2$이면 $z=(-i,2+i)^T$이다. 이 규약에서 복소 선형범함수는 $x$를 내적의 두 번째 인수에 넣어 표현한다.

**정리 4.7 (수반의 존재와 유일성).** 선형사상 $T:V\to W$에 대해

$$\langle y,Tx\rangle_W=\langle T^\dagger y,x\rangle_V\quad(x\in V,\ y\in W)$$

를 만족하는 유일한 선형사상 $T^\dagger:W\to V$가 존재한다. 정규직교기저에서 $T$의 표현행렬이 $A$이면 $T^\dagger$의 표현행렬은 $A^*$이다.

**증명.** 고정한 $y$에 대해 $x\mapsto\langle y,Tx\rangle_W$는 선형범함수다. Riesz 표현벡터를 $T^\dagger y$로 정한다. $y=ay_1+by_2$일 때 범함수는 $\bar a\langle y_1,Tx\rangle+\bar b\langle y_2,Tx\rangle$이다. 이 범함수의 표현벡터는 $aT^\dagger y_1+bT^\dagger y_2$이므로 유일성에 의해 $T^\dagger$가 선형이다. 정규직교좌표에서는 $y^*Ax=(A^*y)^*x$이므로 행렬 표현이 따른다. $\square$

일반 기저에서 내적의 Gram 행렬이 각각 $G_V,G_W$이면 좌표에서 $y^*G_WAx=(By)^*G_Vx$이다. 모든 $x,y$에 대한 등식은 $G_WA=B^*G_V$를 뜻하므로 $B=G_V^{-1}A^*G_W$이다. 또

$$
(\text{im}T)^\perp=\ker T^\dagger,\qquad
(\text{im}T^\dagger)^\perp=\ker T.
$$

첫째 등식은 $y\perp\text{im}T\iff \langle T^\dagger y,x\rangle=0$ ($\forall x$) $\iff T^\dagger y=0$에서 나온다. 둘째 등식은 $\langle T^\dagger y,x\rangle=0$ ($\forall y$) $\iff Tx=0$에서 나온다. 직교여공간을 다시 취하면 $\text{im}T=(\ker T^\dagger)^\perp$, $\text{im}T^\dagger=(\ker T)^\perp$이다.

## 4.5. 사영(projection)과 정사영(orthogonal projection)

### 4.5.1. 사영은 직합의 한 성분을 취하는 선형사상이다

**정의 4.3.** 선형사상 $P:V\to V$가 $P^2=P$이면 사영이라 한다. 이 성질을 멱등성이라 한다.

**정리 4.8.** 사영 $P$에 대해 $V=\text{im}P\oplus\ker P$이며,

$$x=Px+(I-P)x,\quad \text{im}P=\{x:Px=x\},\quad
\text{im}(I-P)=\ker P,\quad\ker(I-P)=\text{im}P.$$

**증명.** $P(Px)=Px$이므로 상의 모든 벡터를 고정한다. 역으로 $Px=x$이면 $x$는 상에 속한다. $P(I-P)=0$이므로 $(I-P)x\in\ker P$이고, $x\in\ker P$이면 $(I-P)x=x$이므로 $\text{im}(I-P)=\ker P$이다. $\ker(I-P)=\{x:Px=x\}$이다. 상과 핵에 동시에 속하는 $x$는 $x=Px=0$이므로 직합이다. $\square$

역으로 $V=W\oplus U$이면 유일한 분해 $x=w+u$를 이용해 $P(w+u)=w$로 정의할 수 있다. 두 분해를 성분별로 선형결합하면 선형성이 나오고 $P(w)=w$이므로 $P^2=P$이다. 이 사영의 상은 $W$, 핵은 $U$다. 따라서 상과 핵을 모두 지정하면 사영이 유일하다.

$P^k=P$ ($k\ge1$), $(I-P)^2=I-P$이며 $r(I-P)=\dim V-r(P)$이다.  
상의 기저와 핵의 기저를 순서대로 붙이면 표현행렬은 $\text{diag}(I_r,0)$이다. 따라서 03 §7의 닮음에 대한 대각합 불변성으로 $\text{tr}P=r(P)$이다. 이 장의 체에서는 $P-I=-(I-P)$가 멱등일 필요충분조건은 $P=I$이다. 실제로 $(P-I)^2=I-P$이므로 $(P-I)^2=P-I$이면 $2(I-P)=0$이다. 관련 용어로 멱영은 $A^k=0$인 양의 정수 $k$가 존재하는 경우, 대합은 $A^2=I$인 경우, 멱항은 $A-I$가 멱영인 경우를 뜻한다.

### 4.5.2. 정사영의 존재, 공식과 최소거리

**정리 4.9 (부분공간에 대한 정사영).** $V$를 유한차원 내적공간이라 하고 $W\le V$를 부분공간이라 하자. 내적은 두 번째 인수에 대해 선형인 규약을 사용한다.

정사영 $P_W$는 직교직합 $V=W\oplus_\perp W^\perp$에서 각 벡터의 $W$ 성분을 취하는 사영이다. 즉, 모든 $x\in V$에 대해 $P_Wx$는 다음 두 조건을 만족하는 유일한 벡터 $p$다.

$$
p\in W,\qquad x-p\in W^\perp.
$$

$W$의 정규직교기저가 $(q_1,\ldots,q_k)$이면

$$
P_Wx=\sum_{i=1}^k \langle q_i,x\rangle q_i.
$$

특히 $V=F^n$에 표준내적을 주고 $Q=[q_1\ \cdots\ q_k]\in F^{n\times k}$라 두면, $P_W$의 표준기저에 대한 표현행렬은 $QQ^*$이다.

**증명.**

**1. 정사영의 존재와 유일성.** 직교직합 $V=W\oplus_\perp W^\perp$에 의해 모든 $x\in V$는

$$
x=p+r,\qquad p\in W,\quad r\in W^\perp
$$

로 유일하게 분해된다. 이 식에서 $r=x-p$이므로, $p$를 찾는다는 것은 정리의 두 조건을 만족하는 벡터를 찾는 것과 같다. 유일성을 직접 확인하면, $p$와 $p'$가 두 조건을 모두 만족할 때

$$
p-p'\in W,\qquad p-p'=(x-p')-(x-p)\in W^\perp
$$

이다. 따라서 $p-p'\in W\cap W^\perp=\{0\}$이므로 $p=p'$다.

이 유일한 성분을 $P_Wx=p$로 정의한다. $x=p+r$와 $y=p'+r'$를 각각 직교분해하면, 스칼라 $a,b$에 대해 $ax+by=(ap+bp')+(ar+br')$는 각각 $W$와 $W^\perp$에 속하는 두 성분의 합이다. 분해의 유일성에 의해 $P_W(ax+by)=aP_Wx+bP_Wy$이므로 $P_W$는 선형이다. 또한 $p\in W$이면 그 직교분해는 $p=p+0$이므로 $P_Wp=p$다. 따라서 $P_W^2x=P_W(P_Wx)=P_Wx$이고, $P_W$는 사영이다.

**2. 정규직교기저에서 좌표 계산.** $p\in W$이므로 어떤 스칼라 $c_1,\ldots,c_k$에 대해 $p=\sum_{i=1}^k c_iq_i$로 쓸 수 있다. 잔차 $x-p$가 $W^\perp$에 속하려면 각 기저벡터 $q_j$에 대해 $\langle q_j,x-p\rangle=0$이어야 한다. 두 번째 인수에 대한 선형성을 적용하면

$$
\begin{aligned}
0
&=\langle q_j,x-p\rangle\\
&=\langle q_j,x\rangle-\sum_{i=1}^k c_i\langle q_j,q_i\rangle\\
&=\langle q_j,x\rangle-c_j.
\end{aligned}
$$

마지막 등식에서는 $i\ne j$인 항의 내적이 $0$이고, $i=j$인 항의 내적이 $1$이다. 따라서 $c_j=\langle q_j,x\rangle$이다. **$c_j$는 정사영 벡터 $p$의 $j$번째 좌표인 스칼라**이고, $c_jq_j$는 그 좌표에 해당하는 벡터다. 이 벡터들을 합하면

$$
P_Wx=p=\sum_{i=1}^k \langle q_i,x\rangle q_i
$$

를 얻는다. $W=\{0\}$이면 빈 합을 $0$으로 해석한다.

**3. 행렬 표현.** 표준내적에서는 $\langle q_i,x\rangle=q_i^*x$이다. 따라서 $Q^*x$는 위에서 구한 스칼라 좌표들을 모은 열벡터다.

$$
Q^*x=
\begin{pmatrix}
\langle q_1,x\rangle\\
\vdots\\
\langle q_k,x\rangle
\end{pmatrix}
=
\begin{pmatrix}
c_1\\
\vdots\\
c_k
\end{pmatrix}.
$$

이 좌표벡터에 $Q$를 곱하면 $Q$의 각 열 $q_i$에 계수 $c_i$를 곱해 더하므로 $Q(Q^*x)=\sum_{i=1}^k c_iq_i=P_Wx$이다. 따라서 **$Q^*$는 정사영의 좌표를 계산하고, $Q$는 그 좌표로 $W$ 안의 벡터를 구성한다.** 모든 $x$에 대해 이 합성이 $P_Wx$를 주므로 표현행렬은 $QQ^*$이다. $\square$

**따름정리 (최소거리).** 임의의 $w\in W$에 대해

$$\|x-w\|^2=\|x-P_Wx\|^2+\|P_Wx-w\|^2.$$

실제로 $x-w=(x-P_Wx)+(P_Wx-w)$이고 첫 항은 $W^\perp$, 둘째 항은 $W$에 속한다. 따라서 $w=P_Wx$에서만 최소거리 $\|x-P_Wx\|$를 얻는다. 아핀공간 $a+W$에서는 $x-a$를 $W$에 사영한 뒤 $a$를 더한 $a+P_W(x-a)$가 가장 가까운 점이다.

**정리 4.10 (대수적 판정).** 선형사상 $P$가 정사영일 필요충분조건은 $P^2=P$와 $P^\dagger=P$이다.

**증명.** 정사영이면 $u=Pu+(I-P)u$와 $v=Pv+(I-P)v$의 두 종류 성분이 서로 직교하므로 $\langle u,Pv\rangle=\langle Pu,Pv\rangle=\langle Pu,v\rangle$이다. 수반의 유일성에 의해 $P^\dagger=P$이다. 역으로 멱등이고 자기수반이면 $v\in\ker P$에 대해 $\langle Px,v\rangle=\langle x,P^\dagger v\rangle=0$이다. 따라서 4.8의 직합이 직교직합이다. $\square$

정사영 $P$에 대해 $I-P$는 여공간으로의 정사영이다. $\|x\|^2=\|Px\|^2+\|(I-P)x\|^2$이므로 $\|Px\|\le\|x\|$이다. 또한 $\langle x,Px\rangle=\langle Px,Px\rangle\ge0$이고 $\langle x,(I-P)x\rangle\ge0$이다. 자기수반 연산자의 준정부호 순서로 $0\preceq P\preceq I$라고 쓴다.

**예제 4.4 (같은 상을 갖는 두 사영).** $x=(3,1)^T$, $W=\text{span}((1,2)^T)$라 하자.

$$P_W=\frac15\begin{pmatrix}1&2\\2&4\end{pmatrix},\qquad P_Wx=(1,2)^T,\qquad x-P_Wx=(2,-1)^T.$$

잔차는 $(1,2)(2,-1)^T=0$을 만족한다. 한편 $S=\begin{pmatrix}1&0\\2&0\end{pmatrix}$는 $S^2=S$, $\text{im}S=W$, $\ker S=\text{span}(e_2)$이다. 이때 $Sx=(3,6)^T$이고 잔차는 $(0,-5)^T$이다. 잔차와 $(1,2)^T$의 내적이 $-10$이므로 $S$는 정사영 조건을 만족하지 않는다.

$$
\begin{array}{c|cc}
& P_W & S\\ \hline
\text{상}&W&W\\
\text{핵}&\text{span}((2,-1)^T)&\text{span}(e_2)\\
\|x-\text{사영값}\|^2&5&25
\end{array}
$$

**예제 4.5 (가중 내적).** $G=\text{diag}(2,1)$, $W=\text{span}(u)$, $u=(1,1)^T$, $x=(1,0)^T$라 하자. 가중 정사영을 $cu$로 놓으면 $u^*G(x-cu)=0$, 즉 $2-3c=0$이다. 따라서 가중 정사영은 $(2/3,2/3)^T$이다. 이 내적에서 사영행렬은 $u(u^*Gu)^{-1}u^*G$이며, 자기수반 조건은 $P^*G=GP$이다. 일반적으로 $W$의 기저를 열로 갖는 $B$에 대해 $B^*GB$는 가역이다. 실제로 $z\ne0$이면 $Bz\ne0$이라서 $z^*B^*GBz>0$이다. $p=Bc$를 대입하면 잔차의 직교 조건 $B^*G(x-Bc)=0$에서 $P_W=B(B^*GB)^{-1}B^*G$를 얻는다.

## 4.6. 정규방정식(normal equation)과 최소제곱(least squares)

### 4.6.1. 해의 존재와 유일성

최소제곱이란, $X\in F^{n\times p}$, $y\in F^n$에 대해 $\|y-X\beta\|^2$를 최소화하는 $\beta\in F^p$를 찾는 문제다. 

**정리 4.11 (최소제곱과 정규방정식).** $F=\mathbb R$ 또는 $\mathbb C$라 하고, $F^n$과 $F^p$에는 표준내적 $\langle u,v\rangle=u^*v$를 준다. $X\in F^{n\times p}$, $y\in F^n$에 대해 $W=\text{Col}X$라 하자. 주어진 $\hat\beta\in F^p$에 대해 다음 세 조건은 동치다.

1. 모든 $\beta\in F^p$에 대해 $\|y-X\hat\beta\|^2\le \|y-X\beta\|^2$이다.
2. $X\hat\beta=P_Wy$이다.
3. $X^*(y-X\hat\beta)=0$이다. 이를 정리하면 **정규방정식** $X^*X\hat\beta=X^*y$를 얻는다.

**증명.** $u=P_Wy$라 하자. 정리 4.9에 의해 $u\in W$이고 $y-u\in W^\perp$이다.

**1. 최소제곱의 조건은 $X\hat\beta=u$이다.** 임의의 $\beta\in F^p$에 대해 $u$와 $X\beta$가 모두 $W$에 속하므로 $u-X\beta\in W$이다. 따라서

$$
y-X\beta=(y-u)+(u-X\beta)
$$

에서 두 항은 서로 직교한다. 피타고라스 항등식에 의해

$$
\|y-X\beta\|^2=\|y-u\|^2+\|u-X\beta\|^2
\ge \|y-u\|^2.
$$

이 하한이 실제로 달성됨을 확인해야 한다. $u\in W=\text{im}X$이므로 $X\beta_*=u$인 $\beta_*\in F^p$가 적어도 하나 존재한다. 이 $\beta_*$에서는 두 번째 항이 $0$이므로 최솟값은 $\|y-u\|^2$이다. 따라서 $\hat\beta$가 최솟값을 달성할 필요충분조건은 $\|u-X\hat\beta\|^2=0$, 즉 $X\hat\beta=u$이다. 이로써 조건 1과 2의 동치 및 최소제곱해의 존재가 증명된다.

**2. 정사영의 잔차 조건을 행렬식으로 표현한다.** $X\hat\beta$는 항상 $W$에 속한다. 따라서 정리 4.9의 정사영 판정 조건에 의해

$$
X\hat\beta=P_Wy
\quad\Longleftrightarrow\quad
y-X\hat\beta\in W^\perp.
$$

이제 $X=[x_1\ \cdots\ x_p]$라 하면, 임의의 $r\in F^n$에 대해

$$
X^*r=
\begin{pmatrix}
x_1^*r\\
\vdots\\
x_p^*r
\end{pmatrix}.
$$

따라서 $X^*r=0$이면 $r$은 $X$의 모든 열과 직교한다. 임의의 $w\in W$는 $w=\sum_{j=1}^p a_jx_j$로 쓸 수 있으므로

$$
\langle w,r\rangle
=\sum_{j=1}^p\overline{a_j}\langle x_j,r\rangle
=0.
$$

그러므로 $r\in W^\perp$이다. 역으로 $r\in W^\perp$이면 각 열 $x_j$가 $W$에 속하므로 $x_j^*r=0$이고, 따라서 $X^*r=0$이다. 이 동치에 $r=y-X\hat\beta$를 대입하면 조건 2와 3의 동치를 얻는다. $\square$

#### 정규방정식의 가해성을 대수적으로 확인하기

$K=X^*X\in F^{p\times p}$라 하자. 먼저 $\ker K=\ker X$의 양방향을 확인한다. $Xz=0$이면 $Kz=X^*(Xz)=0$이다. 반대로 $Kz=0$이면

$$
0=z^*Kz=z^*X^*Xz=(Xz)^*(Xz)=\|Xz\|^2
$$

이므로 $Xz=0$이다. 이제 유한차원에서 $\text{im}A^*=(\ker A)^\perp$라는 정리 4.7의 관계를 이용한다. $K^*=K$이므로

$$
\text{im}K
=\text{im}K^*
=(\ker K)^\perp
=(\ker X)^\perp
=\text{im}X^*.
$$

우변 $X^*y$는 $\text{im}X^*$에 속하므로 $\text{im}K$에도 속한다. 이는 $K\beta=X^*y$를 만족하는 $\beta$가 존재한다는 뜻이다.

**첨가행렬을 이용한 확인.** 위에서 두 상이 같음을 보였으므로 $r(K)=r(X^*)$이다. $[K\mid X^*y]$에는 $K$의 열이 모두 들어 있으므로 열공간의 차원은 $r(K)$ 이상이다. 또한

$$
[K\mid X^*y]=[X^*X\mid X^*y]=X^*[X\mid y]
$$

이므로 첨가행렬의 모든 열은 $\text{im}X^*$에 속한다. 따라서

$$
r(K)\le r([K\mid X^*y])\le r(X^*)=r(K).
$$

결국 계수행렬과 첨가행렬의 계수가 같으므로, 02 §5.5의 첨가행렬 판정에 의해서도 해가 존재한다.

#### 해집합, 적합값의 유일성, 최소노름해

최소제곱해 하나를 $\beta_0$라 하자. 정리 4.11에 의해 $X\beta_0=P_Wy$이다. 다른 벡터 $\beta$가 최소제곱해일 필요충분조건은

$$
X\beta=P_Wy
\quad\Longleftrightarrow\quad
X\beta=X\beta_0
\quad\Longleftrightarrow\quad
\beta-\beta_0\in\ker X
$$

이다. 따라서 해집합은 $\beta_0+\ker X$이다.

임의의 $\beta\in F^p$에 대해 $r_0=y-X\beta_0$라 두면

$$
y-X\beta=r_0-X(\beta-\beta_0).
$$

$r_0\in W^\perp$이고 $X(\beta-\beta_0)\in W$이므로 두 항은 직교한다. 따라서

$$
\|y-X\beta\|^2 = \|y-X\beta_0\|^2+\|X(\beta-\beta_0)\|^2.
$$

즉, **최솟값보다 얼마나 커지는지는 적합값의 차이 $X(\beta-\beta_0)$의 노름 제곱으로 정확히 결정된다.** 모든 최소제곱해가 만드는 적합값은 $P_Wy$이고 잔차는 $y-P_Wy$이므로 둘 다 유일하다. 계수벡터가 유일할 필요충분조건은 $\ker X=\{0\}$이며, 차원정리 $\dim\ker X+r(X)=p$에 의해 이는 $r(X)=p$와 동치다.

마지막으로 **해들 중 계수벡터의 노름이 가장 작은 해**를 구하자. $\beta_0$를 다음과 같이 직교분해한다.

$$
\beta_0=\beta_\perp+h_0,\qquad
\beta_\perp=P_{(\ker X)^\perp}\beta_0,\qquad h_0\in\ker X.
$$

$Xh_0=0$이므로 $X\beta_\perp=X\beta_0$이고, 따라서 $\beta_\perp$도 최소제곱해다. 모든 최소제곱해는 $\beta_\perp+h$ ($h\in\ker X$)로 쓸 수 있으며, $\beta_\perp\perp h$이므로

$$
\|\beta_\perp+h\|^2=\|\beta_\perp\|^2+\|h\|^2.
$$

이 값은 $h=0$일 때에만 최소다. 따라서 **최소노름해는 유일하며 $P_{(\ker X)^\perp}\beta_0$이다.**

### 4.6.2. 최대 열계수와 QR을 이용한 계산

$r(X)=p$이면 $\ker K=\{0\}$이므로 $K$가 가역이다. 이 경우

$$\hat\beta=(X^*X)^{-1}X^*y,\qquad P_X=X(X^*X)^{-1}X^*.$$

검산하면 $P_X^2=XK^{-1}KK^{-1}X^*=P_X$이고, $(K^{-1})^*=(K^*)^{-1}=K^{-1}$이므로 $P_X^*=P_X$이다. 또한 $P_Xy\in\text{Col}X$, $P_XXz=Xz$이므로 상이 정확히 $\text{Col}X$이다. 따라서 $r(P_X)=\text{tr}P_X=p$이다.

축소 QR 분해를 이용한 최소제곱 계산: $X\in F^{n\times p}$의 열이 선형독립이라고 하자. Gram–Schmidt로 축소 QR 분해

$$
X=QR,\qquad Q\in F^{n\times p},\quad R\in F^{p\times p}
$$

를 구한다. $Q=[q_1\ \cdots\ q_p]$의 열은 정규직교하므로 $(Q^*Q)_{ij}=q_i^*q_j=\delta_{ij}$이다. 따라서 $Q^*Q=I_p$이다. 또한 $R$은 상삼각행렬이며, 각 대각성분은 Gram–Schmidt에서 정규화하기 전의 벡터 $w_i$의 노름 $\|w_i\|>0$이다. 따라서 $R$과 $R^*$는 모두 가역이다.

최소제곱 조건 $X^*(y-X\hat\beta)=0$에 $X=QR$을 대입하면

$$
\begin{aligned}
0
&=(QR)^*(y-QR\hat\beta)\\
&=R^*Q^*y-R^*\underbrace{Q^*Q}_{I_p}R\hat\beta\\
&=R^*(Q^*y-R\hat\beta).
\end{aligned}
$$

$R^*$가 가역이므로 마지막 식이 성립할 필요충분조건은 $Q^*y-R\hat\beta=0$이다. 따라서 **상삼각계 $R\hat\beta=Q^*y$를 후진대입으로 풀면 유일한 최소제곱 계수벡터**를 얻는다. 적합값은 이 상삼각계를 이용해 $X\hat\beta=Q(R\hat\beta)=QQ^*y$ 로 구한다. $R$이 가역이므로 $\text{Col}X=\text{Col}Q$이고, $QQ^*$는 이 열공간으로의 정사영행렬이다. 특히 $p<n$이면 **$Q^*Q=I_p$이고, $QQ^*$는 $F^n$에서 $p$차원 열공간으로 보내는 정사영**이다.

### 4.6.3. 열이 종속일 때의 계산

**예제 4.7.** $u=(1,2,0)^T$, $X=[u\ 2u]$, $y=(2,1,3)^T$라 하자. $u^Tu=5$, $u^Ty=4$이므로 $P_Xy=(4/5)u$이다. $X\beta=u(\beta_1+2\beta_2)$이므로 모든 최소제곱해는

$$\hat\beta=(4/5,0)^T+t(-2,1)^T,\qquad t\in\mathbb R$$

이다. 그 가운데 $(4/25,8/25)^T$는 $\beta_1+2\beta_2=4/5$를 만족하고 핵의 기저 $(-2,1)^T$에 직교하므로 최소노름해다. 잔차 $(6/5,-3/5,3)^T$는 $u$에 직교한다.

일반적으로 독립인 원래 열을 골라 $X_1$로 두면 $\text{Col}X_1=\text{Col}X$가 되도록 선택할 수 있다. 예를 들어 02 §6.5에 따라 RREF에서 피벗 열 번호를 찾고 원래 행렬의 열을 고른다. 이때 $P_X=X_1(X_1^*X_1)^{-1}X_1^*$이다. $X=0$이면 $P_X=0$이고 모든 계수벡터가 해다.

**정리 (일반화역행렬을 이용한 열공간 정사영).** $F=\mathbb R$ 또는 $\mathbb C$라 하고, $F^n$과 $F^p$에는 표준내적을 준다. $X\in F^{n\times p}$에 대해

$$
K=X^*X\in F^{p\times p},\qquad W=\text{Col}X
$$

라 하자. $G\in F^{p\times p}$가 $KGK=K$를 만족하면 $G$를 $K$의 **일반화역행렬**이라 한다. 이러한 $G$는 항상 존재하며, 어느 것을 택하든

$$
XGX^*=P_X
$$

가 성립한다. 여기서 $P_X$는 $W$로의 정사영행렬이다.

**1. $K$의 핵과 상**

먼저 $\ker K=\ker X$임을 보인다. $z\in\ker X$이면 $Xz=0$이므로 $Kz=X^*(Xz)=0$이다. 반대로 $z\in\ker K$이면

$$
0=z^*Kz=z^*X^*Xz=(Xz)^*(Xz)=\|Xz\|^2
$$

이므로 $Xz=0$이다. 따라서 두 핵은 $F^p$의 같은 부분공간이다. 차원정리를 적용하면

$$
\text{rank}K =p-\dim\ker K =p-\dim\ker X =\text{rank}X
$$

이다. 여기서 빼기의 기준은 $n$이 아니라 $p$다. $K$와 $X$ 모두 정의역이 $F^p$이기 때문이다.

다음으로 $\text{im}K=\text{im}X^*$임을 보인다. 임의의 $z\in F^p$에 대해 $Kz=X^*(Xz)$이므로 $\text{im}K\subseteq\text{im}X^*$이다. 또한 $\text{rank}X^*=\text{rank}X$이므로

$$
\dim\text{im}K
=\text{rank}X
=\text{rank}X^*
=\dim\text{im}X^*.
$$

유한차원에서 같은 차원을 갖는 두 부분공간 사이에 포함관계가 있으면 두 공간은 같다. 따라서 모든 $y\in F^n$에 대해

$$
X^*y\in\text{im}X^*=\text{im}K.
$$

즉, $Kt=X^*y$를 만족하는 $t\in F^p$가 적어도 하나 존재한다.

**2. 임의의 일반화역행렬이 같은 정사영을 주는 이유**

$KGK=K$인 $G$를 하나 잡고, $y\in F^n$를 임의로 고정한다. 앞에서 얻은 $t$에 대해 $\beta_G=GX^*y$라 두면

$$
K\beta_G
=KGX^*y
=KG(Kt)
=(KGK)t
=Kt
=X^*y.
$$

따라서 $\beta_G$와 $t$는 **같은 정규방정식의 해**다. 두 식을 빼면 $K(\beta_G-t)=0$이므로 $\beta_G-t\in\ker K$이다. 그런데 $\ker K=\ker X$이므로

$$
X(\beta_G-t)=0
\quad\Longrightarrow\quad
X\beta_G=Xt.
$$

일반화역행렬을 적용해 얻은 계수벡터와 $t$의 차이는 $X$가 영벡터로 보내는 방향에 놓인다.

이제 $u=X\beta_G=XGX^*y$라 하자. $u$는 $X$를 적용해 얻은 벡터이므로 $u\in W$이다. 또한

$$
X^*(y-u)=X^*y-X^*X\beta_G=X^*y-K\beta_G=0.
$$

임의의 $w\in W$는 $w=Xa$로 쓸 수 있으므로

$$
\langle w,y-u\rangle
=(Xa)^*(y-u)
=a^*X^*(y-u)
=0.
$$

따라서 $y-u\in W^\perp$이다. 정리 4.9에 의해 $u\in W$이고 $y-u\in W^\perp$인 벡터는 $P_Xy$로 유일하다. 그러므로 모든 $y\in F^n$에 대해 $XGX^*y=P_Xy$이고, 따라서 $XGX^*=P_X$이다.

**3. 일반화역행렬의 구체적 구성**

$r=\text{rank}X$라 하자. $r=0$이면 $X=0$과 $K=0$이므로 $G=0$을 택할 수 있다. 이제 $r>0$이라 하자.

$X$의 열 중 선형독립인 $r$개를 골라 앞에 배치한다. 이 열 순열을 나타내는 행렬을 $\Pi$라 하면

$$
\widetilde X=X\Pi=[X_1\ X_2],
\qquad X_1\in F^{n\times r}.
$$

$X_1$의 열들은 $\text{Col}X$의 기저이므로 $X_2$의 각 열을 $X_1$의 열들의 선형결합으로 쓸 수 있다. 그 계수들을 모아 $C\in F^{r\times(p-r)}$로 두면 $X_2=X_1C$이다. 따라서

$$
\widetilde X=X_1B,\qquad B=[I_r\ C],
\qquad
\widetilde K=\widetilde X^*\widetilde X=B^*G_1B,
\qquad G_1=X_1^*X_1.
$$

$X_1$의 열들이 독립이므로 $z\ne0$이면 $X_1z\ne0$이다. 따라서 $z^*G_1z=\|X_1z\|^2>0$이다. 이로부터 $\ker G_1=\{0\}$이고, $G_1$은 정사각행렬이므로 가역이다. 이제

$$
\widetilde G=
\begin{pmatrix}
G_1^{-1}&0\\
0&0_{(p-r)\times(p-r)}
\end{pmatrix}
$$

로 두면

$$
B\widetilde G B^*
=[I_r\ C]
\begin{pmatrix}G_1^{-1}&0\\0&0\end{pmatrix}
\begin{pmatrix}I_r\\C^*\end{pmatrix}
=G_1^{-1}.
$$

따라서

$$
\widetilde K\widetilde G\widetilde K
=B^*G_1(B\widetilde G B^*)G_1B
=B^*G_1B
=\widetilde K.
$$

이는 재배열한 열 순서에서의 구성이다. 원래 열 순서에서는 $\widetilde K=\Pi^*K\Pi$이므로 $G=\Pi\widetilde G\Pi^*$로 둔다. 순열행렬은 $\Pi^*\Pi=\Pi\Pi^*=I_p$를 만족하므로

$$
KGK
=\Pi(\widetilde K\widetilde G\widetilde K)\Pi^*
=\Pi\widetilde K\Pi^*
=K.
$$

따라서 원래 $K$의 일반화역행렬도 얻었다. $r=p$이면 위 구성에서 $C$와 영 블록은 비어 있고, $G=K^{-1}$이 된다. $\square$

**Moore–Penrose 역행렬과의 관계.** $K^+$는 정의 조건 중 하나로 $KK^+K=K$를 만족하므로 위 정리에 $G=K^+$를 대입할 수 있다. 또한 $XX^+$는 Moore–Penrose 조건에 의해 자기수반이고, $XX^+X=X$이므로

$$
(XX^+)^2=(XX^+X)X^+=XX^+.
$$

그 상은 $\text{Col}X$에 포함되고, $Xz\in\text{Col}X$에 대해 $(XX^+)Xz=Xz$이므로 상은 정확히 $\text{Col}X$이다. 따라서 $XX^+$ 역시 이 공간으로의 정사영이며,

$$
\boxed{X(X^*X)^+X^*=XX^+=P_X}
$$

가 성립한다. Moore–Penrose 역행렬 정의와 계산은 06 §6.5에서 다룬다.

## 4.7. 여러 정사영의 합·곱과 분할 정사영

### 4.7.1. 포함, 교집합과 직교합

**정리 4.12 (중첩된 부분공간의 정사영).** 유한차원 내적공간 $V$의 부분공간 $U,W$가 $U\subseteq W$를 만족한다고 하자. $P_U,P_W$를 각각 $U,W$로의 정사영이라 하면

$$
P_WP_U=P_UP_W=P_U, \qquad P_W-P_U=P_{W\cap U^\perp}.
$$

**증명.** 정리 4.9에 의해 부분공간 $M$으로의 정사영 $P_M$은 각 $x\in V$를 $x=P_Mx+(x-P_Mx)$로 분해한다. 이때 $P_Mx\in M$이고 $x-P_Mx\in M^\perp$이다. 특히 $P_M$은 $M$의 모든 벡터를 고정하며 (정리 4.8), $\ker P_M=M^\perp$이다. 실제로 $z\in M^\perp$이면 직교분해가 $z=0+z$이므로 $P_Mz=0$이고, 반대로 $P_Mz=0$이면 $z=z-P_Mz\in M^\perp$이다.

**1. 두 정사영의 합성을 계산한다.** 임의의 $x\in V$에 대해 $P_Ux\in U\subseteq W$이다. $P_W$는 $W$의 벡터를 고정하므로

$$
P_W(P_Ux)=P_Ux.
$$

모든 $x$에 대해 성립하므로 $P_WP_U=P_U$이다. 이제 수반을 취한다. 합성의 수반은 순서가 뒤집히고, 정사영은 자기수반이므로

$$
P_UP_W=P_U^*P_W^*=(P_WP_U)^*=P_U^*=P_U.
$$

**2. 차가 $W\cap U^\perp$로의 정사영임을 보인다.** 임의의 $x\in V$에 대해 $z=(P_W-P_U)x$라 두자. $P_Wx\in W$이고 $P_Ux\in U\subseteq W$이므로, 두 벡터의 차 $z$도 $W$에 속한다. 또한

$$P_Uz=P_UP_Wx-P_U^2x=P_Ux-P_Ux=0.$$

여기서 $P_UP_W=P_U$와 멱등성 $P_U^2=P_U$를 사용했다. 따라서 $z\in\ker P_U=U^\perp$이며, 결국 $z\in W\cap U^\perp$이다.

이제 잔차를 계산하면

$$x-z=(x-P_Wx)+P_Ux$$

이다. 첫째 항 $x-P_Wx$는 $W^\perp$에 속하므로 $W\cap U^\perp$의 모든 벡터와 직교한다. 둘째 항 $P_Ux$는 $U$에 속하므로 역시 $W\cap U^\perp$의 모든 벡터와 직교한다. 따라서 두 항의 합인 $x-z$도 $(W\cap U^\perp)^\perp$에 속한다.

이로써 $z$는 정리 4.9의 두 조건

$$
z\in W\cap U^\perp,\qquad x-z\in(W\cap U^\perp)^\perp
$$

을 모두 만족한다. 그 조건을 만족하는 벡터는 유일하므로 $z=P_{W\cap U^\perp}x$이다. 모든 $x$에 대해 성립하므로 $P_W-P_U=P_{W\cap U^\perp}$이다. $\square$

**정리 4.13.** 두 정사영 $P,Q$에 대해 다음이 성립한다.

- $PQ=QP$이면 $PQ$는 $\text{im}P\cap\text{im}Q$로의 정사영이다. 
  - 실제로 $(PQ)^*=QP=PQ$, $(PQ)^2=P^2Q^2=PQ$이다. $PQx=QPx$는 두 상에 속하고, 교집합의 $z$는 $PQz=z$를 만족한다. 일반 멱등행렬에서도 교환하면 같은 계산으로 곱의 멱등성과 상의 교집합을 얻는다.
- $P+Q$가 정사영일 필요충분조건은 $\text{im}P\perp\text{im}Q$이다. 두 상이 직교하면 $PQ=QP=0$이므로 합은 자기수반이고 멱등이다. 역으로 합이 멱등이면 $PQ+QP=0$이다. 좌우에 $P$를 곱하면 $2PQP=0$이고 $\|QPx\|^2=x^*PQP x=0$이므로 $QP=0$이다. 수반으로 $PQ=0$이다. 따라서 $\text{im}P\subseteq\ker Q=(\text{im}Q)^\perp$이다.

예를 들어 $\mathbb R^2$에서 $P=\text{diag}(1,0)$, $Q=\frac12\begin{pmatrix}1&1\\1&1\end{pmatrix}$이면 $PQ=\frac12\begin{pmatrix}1&1\\0&0\end{pmatrix}$이고 $(PQ)^2=\frac12PQ$이다. 두 사영이 교환하지 않는 경우이며 이 곱은 사영이 아니다.

### 4.7.2. 설명변수 블록의 순차적 직교화
앞선 증명에서는 **직교직합, 교집합 등식, 계수 공식**을 한 단계에 묶고, 열공간의 합에 대한 증명을 별도 단계로 세었다. 네 결론이 모두 들어 있었지만, 증명의 단계 번호와 결론의 번호가 일치하지 않아 확인하기 어려웠다. 아래에서는 네 결론을 각각 증명한다.

**정리 4.14 (분할 정사영).** $F=\mathbb R$ 또는 $\mathbb C$라 하고, $F^n$에 표준내적을 준다. 행의 개수가 $n$인 두 행렬 $X_0,X_1$에 대해

$$
X=[X_0\ X_1],\qquad W=\text{Col}X,\qquad W_0=\text{Col}X_0
$$

라 하자. $P_0$를 $W_0$로의 정사영으로 두고,

$$
Z=(I_n-P_0)X_1,\qquad W_1=\text{Col}Z
$$

로 **정의**한다. $P_X$와 $P_Z$는 각각 $W$와 $W_1$로의 정사영이다. 그러면 다음이 성립한다.

1. $W=W_0\oplus_\perp W_1$이다.
2. $W_1=W\cap W_0^\perp$이다.
3. $P_X=P_0+P_Z$이다.
4. $r(X)=r(X_0)+r(Z)$이다.

**증명.**

**1. $W=W_0\oplus_\perp W_1$을 증명한다.** $X_0$과 $X_1$은 모두 $X$의 열 블록이므로 $W_0\subseteq W$이고 $\text{Col}X_1\subseteq W$이다. $X_1$의 각 열 $x_{1j}$에 대응하는 $Z$의 열은

$$
z_j=x_{1j}-P_0x_{1j}
$$

이다. $x_{1j}\in W$이고 $P_0x_{1j}\in W_0\subseteq W$이므로 그 차 $z_j$도 $W$에 속한다. 따라서 $Z$의 열들이 생성하는 $W_1$도 $W$에 포함된다. $W$는 덧셈에 닫혀 있으므로 $W_0+W_1\subseteq W$이다.

역으로 임의의 $x\in W$를 택한다. 열공간의 정의에 의해 $x=X_0a+X_1b$인 계수벡터 $a,b$가 존재한다. 따라서

$$
x=(X_0a+P_0X_1b)+(I_n-P_0)X_1b
=(X_0a+P_0X_1b)+Zb.
$$

첫째 항은 $W_0$에 속하는 두 벡터의 합이다. 둘째 항 $Zb$는 $Z$의 열들의 선형결합이므로 $W_1=\text{Col}Z$에 속한다. 따라서 임의로 택한 $x$가 $W_0+W_1$에 속하므로 $W\subseteq W_0+W_1$이다. 두 포함관계로 $W=W_0+W_1$을 얻는다.

이제 각 $z_j=x_{1j}-P_0x_{1j}$는 $W_0$로의 정사영 잔차이므로 $W_0^\perp$에 속한다. 따라서 그 선형결합 전체인 $W_1$도 $W_0^\perp$에 포함된다. 특히 $v\in W_0\cap W_1$이면 $v\in W_0\cap W_0^\perp$이므로 $\langle v,v\rangle=0$, 즉 $v=0$이다. 따라서 두 부분공간의 합은 직교직합이다.

**2. $W_1=W\cap W_0^\perp$를 증명한다.** 1번에서 $W_1\subseteq W$와 $W_1\subseteq W_0^\perp$를 각각 보였으므로 $W_1\subseteq W\cap W_0^\perp$이다.

역으로 $v\in W\cap W_0^\perp$를 택한다. 1번의 직교직합에 의해 $v=w_0+w_1$인 $w_0\in W_0$, $w_1\in W_1$이 존재한다. $v$와 $w_1$은 모두 $W_0^\perp$에 속하므로 $w_0=v-w_1$도 $W_0^\perp$에 속한다. 따라서 $w_0\in W_0\cap W_0^\perp=\{0\}$이고, $v=w_1\in W_1$이다. 이로써 반대 포함관계도 성립한다.

**3. $P_X=P_0+P_Z$를 증명한다.** 임의의 $y\in F^n$를 택한다. 먼저 $y=P_Xy+r$로 직교분해하면 $r\in W^\perp$이다. $P_Xy\in W$이므로, 1번에 의해 $P_Xy=w_0+w_1$인 $w_0\in W_0$, $w_1\in W_1$이 존재한다. 따라서

$$
y=w_0+w_1+r.
$$

$y-w_0=w_1+r$에서 $w_1$은 $W_0$와 직교하고, $r$도 $W_0\subseteq W$이므로 $W_0$와 직교한다. 따라서 $w_0\in W_0$이고 $y-w_0\in W_0^\perp$이므로, 정사영의 판정 조건에 의해 $w_0=P_0y$이다. 같은 방식으로 $y-w_1=w_0+r\in W_1^\perp$이고 $w_1\in W_1$이므로 $w_1=P_Zy$이다. 따라서 모든 $y\in F^n$에 대해

$$
P_Xy=w_0+w_1=P_0y+P_Zy
$$

이므로 $P_X=P_0+P_Z$이다.

**4. $r(X)=r(X_0)+r(Z)$를 증명한다.** 1번의 직합에서 $W_0$의 기저와 $W_1$의 기저를 이어 붙이면 $W$의 기저가 된다. 따라서 $\dim W=\dim W_0+\dim W_1$이다. 각 행렬의 계수는 열공간의 차원이므로

$$
r(X)=\dim W=\dim W_0+\dim W_1=r(X_0)+r(Z).
$$

$\square$

**예제 4.8.** $X_0=(1,1,1)^T$, $X_1=(0,1,2)^T$, $y=(1,2,2)^T$이다. $P_0X_1=(1,1,1)^T$이므로 $Z=(-1,0,1)^T$이다. 따라서

$$P_0y=\tfrac53(1,1,1)^T,\qquad P_Zy=\frac{Z^Ty}{Z^TZ}Z=\tfrac12(-1,0,1)^T.$$

두 항을 더하면 4.6의 적합값 $(7/6,5/3,13/6)^T$을 얻는다. 또 임의의 $b$에 대해 $a$를 선택해 $X_0a=P_0(y-X_1b)$로 만들면

$$\min_a\|y-X_0a-X_1b\|^2=\|(I-P_0)y-Zb\|^2.$$

이는 $b$의 최소제곱문제를 $X_0$ 성분을 제거한 반응과 설명변수로 푸는 식이다. 08의 Frisch–Waugh–Lovell 정리에서 이 관계를 사용한다.

**Schur 보완으로 얻는 식.** $X$가 최대 열계수이며 두 블록이 비어 있지 않다고 하자. $G=X_0^*X_0$, $H=X_0^*X_1$, $J=X_1^*X_1$으로 두면 $G$는 가역이다. 또한 $Zb=0$이면 $X_1b\in\text{Col}X_0$이므로 어떤 $a$에 대해 $X_0a+X_1b=0$이다. $X$의 독립성으로 $b=0$이다. 따라서

$$S=J-H^*G^{-1}H=X_1^*(I-P_0)X_1=Z^*Z$$

는 가역이다. 03 §9.2 및 §9.4의 블록 분해·역행렬 공식과 같이

$$
X^*X=
\begin{pmatrix}I&0\\H^*G^{-1}&I\end{pmatrix}
\begin{pmatrix}G&0\\0&S\end{pmatrix}
\begin{pmatrix}I&G^{-1}H\\0&I\end{pmatrix}
$$

를 확인한다. $L$을 이 곱의 첫 행렬이라 하면 마지막 행렬은 $L^*$이다. $X(L^*)^{-1}=[X_0\ X_1-X_0G^{-1}H]=[X_0\ Z]$이므로

$$P_X=X(L^*)^{-1}\text{diag}(G^{-1},S^{-1})L^{-1}X^*
=P_0+ZS^{-1}Z^*.$$

4.14의 직교분해는 블록의 계수나 $G,S$의 가역성과 관계없이 성립한다.

### 4.7.3. 자기수반행렬의 합과 계수

**정리 4.15.** 같은 크기의 자기수반행렬 $A,B$에 대해 다음 조건은 동치다.

1. $A^2=A$, $B^2=B$, $AB=0$이다.
2. $P=A+B$는 멱등이며 $r(P)=r(A)+r(B)$이다.
3. $P=A+B$는 멱등이며 $A^2=A$, $B\succeq0$이다.

**증명.** (1)에서 $BA=(AB)^*=0$이므로 $P^2=P$이고 두 상은 직교한다. $P$는 두 상을 고정하며 $\text{im}P$는 두 상의 합에 포함되므로 계수가 더해진다. 또한 $x^*Bx=\|Bx\|^2\ge0$이므로 (3)도 성립한다.

(2)를 가정한다. $\text{im}P\subseteq\text{im}A+\text{im}B$이고 차원은

$$r(A)+r(B)=r(P)\le\dim(\text{im}A+\text{im}B)\le r(A)+r(B).$$

따라서 $\text{im}P=\text{im}A\oplus\text{im}B$이다. $x\in\text{im}A$이면 $Px=x$이므로 $(Ax-x)+Bx=0$이다. 두 항이 각각 서로 다른 직합 성분에 있으므로 $Ax=x$, $Bx=0$이다. 이를 $x=Ay$에 적용하면 $A^2=A$, $BA=0$이다. $x\in\text{im}B$에 대해 $Ax+(Bx-x)=0$을 쓰면 $B^2=B$, $AB=0$이다.

(3)을 가정하면 $P,A$는 정사영이다. $x\in\ker P$에 대해

$$0\le x^*Bx=x^*(P-A)x=-\|Ax\|^2\le0$$

이므로 $\ker P\subseteq\ker A$이다. 직교여공간을 취하면 $\text{im}A\subseteq\text{im}P$이다. 4.12에 의해 $B=P-A$는 $\text{im}P\cap(\text{im}A)^\perp$에 대한 정사영이다. 따라서 $B^2=B$, $AB=0$이다. $\square$

## 연습문제와 해설

### 문제 1. 내적과 사잇각

$(u,v)$가 각각 $((-3,5),(2,7))$, $((2,1,3),(1,2,-4))$, $((2,0,1,-2),(1,5,-3,2))$일 때 $\cos\theta$를 구하라.

**풀이.** 표준내적과 길이를 대입한다.

$$
\begin{array}{c|r|r|r|c}
&u^Tv&\|u\|^2&\|v\|^2&\cos\theta\\ \hline
1&29&34&53&29/\sqrt{34\cdot53}\\
2&-8&14&21&-8/\sqrt{14\cdot21}\\
3&-5&9&39&-5/(3\sqrt{39})
\end{array}
$$

### 문제 2. 넓이와 부피

$(2,3,0)^T,(-1,2,-2)^T$ 및 $(-3,1,-3)^T,(6,-2,6)^T$가 만드는 두 평행사변형의 넓이를 구하라. 또한 $a=(2,0)^T,b=(1,3)^T$에 대한 $\det[a\ b]$ 및 $a=(2,0,0)^T,b=(0,3,0)^T,c=(1,1,1)^T$에 대한 $\det[a\ b\ c]$의 기하학적 의미를 설명하라.

**풀이.** 첫 외적은 $(-6,4,7)^T$이므로 넓이는 $\sqrt{101}$이다. 둘째 쌍의 두 번째 벡터는 첫 번째 벡터의 $-2$배이므로 넓이는 0이다. 2차원에서는 $\det[a\ b]=2\cdot3-0\cdot1=6$이 부호 있는 넓이이며 실제 넓이는 $|6|$이다. 3차원에서는 열을 붙인 행렬이 상삼각이므로 행렬식은 $2\cdot3\cdot1=6$이고 평행육면체의 부피는 $|6|$이다. 예제 4.2의 직선과 평면 교점 계산과 함께 4.2절의 응용이다.

### 문제 3. 복소 내적

$u=(1-i,4+2i,3)^T$, $v=(2,3i,4-i)^T$, $w=(2+i,-2i,4-5i)^T$에 대해 $\overline{\langle u,w\rangle+\langle\|u\|v,u\rangle}$를 계산하라.

**풀이.** $\|u\|^2=2+20+9=31$이며

$$
\begin{aligned}
u^*w&=(1+i)(2+i)+(4-2i)(-2i)+3(4-5i)=9-20i,\\
v^*u&=2(1-i)-3i(4+2i)+(4+i)3=20-11i.
\end{aligned}
$$

$\|u\|$가 실수이므로 $\langle\|u\|v,u\rangle=\sqrt{31}(20-11i)$이다. 따라서 답은 $(9+20\sqrt{31})+i(20+11\sqrt{31})$이다.

### 문제 4. 멱등성과 대각합

$P=\begin{pmatrix}1&1\\0&0\end{pmatrix}$가 정사영인지 판단하고, 일반 멱등행렬에서 $\text{tr}P=r(P)$임을 설명하라.

**풀이.** $P^2=P$이지만 $P^T\ne P$이므로 정사영 조건을 만족하지 않는다. 실제로 상의 벡터 $(1,0)^T$와 핵의 벡터 $(-1,1)^T$의 내적은 $-1$이다. 일반 사영은 4.8에 의해 상과 핵의 직합을 준다. 각 공간의 기저를 결합하면 $P$의 표현행렬은 $\text{diag}(I_r,0)$이고, $\text{tr}(S^{-1}PS)=\text{tr}(PSS^{-1})=\text{tr}P$이므로 대각합은 $r$이다.

### 문제 5. 사영의 합과 정규방정식

(a) $P_U+P_W$가 정사영일 조건을 구하라. (b) $X^*X\beta=X^*y$의 가해성을 계수로 보이라.

**풀이.** (a) 합의 멱등성을 전개하면 $P_UP_W+P_WP_U=0$이다. 양쪽에 $P_U$를 곱하면 $P_UP_WP_U=0$이고, 따라서 $\|P_WP_Ux\|^2=0$이다. 그러므로 $U\subseteq W^\perp$이다. 역으로 $U\perp W$이면 두 교차곱이 0이므로 합은 자기수반이고 멱등이다. (b) $K=X^*X$라 하면 $\ker K=\ker X$에서 $r(K)=r(X)=r(X^*)$이다. $K$의 모든 열은 첨가행렬 $X^*[X\mid y]$의 열이고, 이 행렬의 열들은 $\text{im}X^*$에 속한다. 따라서 $r(K)\le r([K\mid X^*y])\le r(X^*)=r(K)$이다. 첨가 전후 계수가 같으므로 해가 존재한다.

## 참고문헌

- Sheldon Axler, *Linear Algebra Done Right*, 4판, 6A–6C (내적, 정규직교기저, 직교여공간과 최소거리), 7A (수반). 이 노트의 내적은 두 번째 인수에 선형이므로 복소수 식에서는 켤레 위치를 확인한다. [저자 공개본](https://linear.axler.net/LADR4e.pdf)
- Gilbert Strang, MIT 18.06 *Linear Algebra*, 강의 16 (정사영 행렬, 정규방정식과 최소제곱). [MIT OpenCourseWare](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-16-projection-matrices-and-least-squares/)
