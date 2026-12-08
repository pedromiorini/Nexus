"""Contrato conservador de classificação do runner de mutações cognitivas."""
from __future__ import annotations

import base64
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock
import zlib

from tools import cognitivo_mutation as cm
from tools.targeted_mutation import Mutation

TESTS = ("test_mod.py",)

# Event headers and summaries are copied verbatim from the two preserved logs.
UNEXPECTED_SUCCESS_LOG_FIXTURES = (
    (
        "sn_inherit_root_parents_reversed",
        (
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN2')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN5')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN6')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint)",
            "FAIL: test_cli_reports_no_failure_and_exits_0 "
            "(test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests."
            "test_cli_reports_no_failure_and_exits_0)",
            "FAIL: test_k10_under_one_second "
            "(test_semantic_networks_followup_contract.F2Complete.test_k10_under_one_second)",
            "FAIL: test_k9_under_one_second "
            "(test_semantic_networks_followup_contract.F2Complete.test_k9_under_one_second)",
            "FAIL: test_same_items_and_order_on_random_cyclic_graphs "
            "(test_semantic_networks_followup_contract.F3PreservesCurrentResult."
            "test_same_items_and_order_on_random_cyclic_graphs)",
            "FAIL: test_query_matches_the_current_result_on_random_cyclic_graphs "
            "(test_semantic_networks_followup_contract.F8QueryDelegates."
            "test_query_matches_the_current_result_on_random_cyclic_graphs)",
            "UNEXPECTED SUCCESS: test_direct_parent_beats_grandparent "
            "(test_semantic_networks_followup_contract.F7SpecificityKnownGaps."
            "test_direct_parent_beats_grandparent)",
            "UNEXPECTED SUCCESS: test_most_specific_parent_wins_even_when_listed_second "
            "(test_semantic_networks_followup_contract.F7SpecificityKnownGaps."
            "test_most_specific_parent_wins_even_when_listed_second)",
        ),
        "Ran 38 tests in 3.390s",
        "FAILED (failures=9, expected failures=1, unexpected successes=2)",
    ),
    (
        "sn_inherit_not_recursive",
        (
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN1')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN2')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN4')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN4b')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN5')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN6')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint)",
            "FAIL: test_cli_reports_no_failure_and_exits_0 "
            "(test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests."
            "test_cli_reports_no_failure_and_exits_0)",
            "FAIL: test_families_pass_for_a_correct_implementation_and_fail_for_the_block "
            "(test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests."
            "test_families_pass_for_a_correct_implementation_and_fail_for_the_block)",
            "FAIL: test_wrong_golden_fails_sn6_and_exits_1 "
            "(test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests."
            "test_wrong_golden_fails_sn6_and_exits_1)",
            "FAIL: test_chain_of_1500_does_not_hit_recursion_limit "
            "(test_semantic_networks_followup_contract.F1DeepChain."
            "test_chain_of_1500_does_not_hit_recursion_limit)",
            "FAIL: test_same_items_and_order_on_random_cyclic_graphs "
            "(test_semantic_networks_followup_contract.F3PreservesCurrentResult."
            "test_same_items_and_order_on_random_cyclic_graphs)",
            "FAIL: test_query_matches_the_current_result_on_random_cyclic_graphs "
            "(test_semantic_networks_followup_contract.F8QueryDelegates."
            "test_query_matches_the_current_result_on_random_cyclic_graphs)",
            "UNEXPECTED SUCCESS: test_direct_parent_beats_grandparent "
            "(test_semantic_networks_followup_contract.F7SpecificityKnownGaps."
            "test_direct_parent_beats_grandparent)",
        ),
        "Ran 38 tests in 2.443s",
        "FAILED (failures=13, expected failures=2, unexpected successes=1)",
    ),
)
INDEPENDENT_ERROR_LOG_HEADER = (
    "ERROR: test_wrong_types_are_not_coerced "
    "(test_analogical_reasoning_contract.AnalogicalReasoningInvalidInputContractTests."
    "test_wrong_types_are_not_coerced)"
)


def _decode_mutation_log(chunks):
    return zlib.decompress(base64.b85decode(chunks)).decode("utf-8")


# Portable copies of the ordered event blocks and exact Ran/FAILED lines from
# /tmp/pr243-inconclusive-triage/logs/*.log. Compression does not omit evidence.
EXACT_MUTATION_LOG_FIXTURES = {
    "ms_stats_cache_count_dropped": _decode_mutation_log((
        b"c-rk*U2oeq6n)pP;PfP6w)_z%ZH;+=vASD;egIC^mmnc%>RKjBks2?RI34!iM@nwuC3b5YakmBLgF#WGc+Metcu9}O;}7FLv4EBq"
        b"2B?8dpalad<ul-)kmk(t8MQN@Q=>nFqEn$VFohAylBjB!gR)Fg6nQC`6<SfQl{Jjp<X!dZ?C#BIUX{DtFN-SY?hBag2p|rcPm+Rj"
        b"2L&dKe<D$?(GmmPAt#(kNhCuX_X9%S2ni%?*}P~en3ve(I#a@mYu(ICTk&i5gfLVx)-q7&cI#XE6t`i6NTGmqPF^;MP`eI=gGWeR"
        b"j||A4!a{x#iZs0J6Q3tjZR(8c0<ImJN1&qkuj(TkrmHn+N1e2m*t)AnJ;Wt(j*dD<jrGtg+^9>#f#Qrg0aj>!|2~R?jp^)_Rrk14"
        b"vHB|73abHI8bxLdXHrZOSKK{5iPko=Ft?Hai4#y<rx3+)GJ|<4GB>?e@!wR4J&MumRbqUVR0SMV>V_B%PlQTg9?^GaboBnUYn{$x"
        b"@*|O;zLYI9UB~7llO>Fd(WXzZoS=2<DI-c-w`fY02EpJ-QZQQbS}p}G7$Tt40n9Ds#;s1{*)o+<m<x;aGZ?+S#s0>O0>t-_xyNf*"
        b";j<fe{*3Ikd(^qN*Np|JUDd6h2GON$5bEb0$Z0}NsiKRp+2pKX6Cs85J%x{;gqJJV+SQh6@0-u7Zf!)4)*WZZ^}%Y*nNSfk+4Vn2"
        b"eP5q=@uF96lpf5&8w+i$-}MyBp--aG$Kl)Ghvy&0XBWQY(nH2%F~%$=VoH2D`C&jpC<N+M@Q{E+Adi~H5616mFKNF@{p9#ruJhvO"
        b"@2}Uty1yQxhC|fwoT7#sqg6&TEmI%-Ga=oX08f_otj<2dg>U!zoZ^IqWo*cNn`765Nxaun*uh>8_Ij|_E$y{F3p~7gxjP!vCx*2S"
        b"n`!sVT@zuGUtNB9!wf9kb;(UP>g4}wsLL8Goi5t#dr#en|KT?4V4Mfz{7)O_o8jr(g>M=yr7kVy%q`g}I^wP?x1ece^bMWd()!9D"
        b"sTDckm-@JUuzIST%pyHiMQK+=s=EStPJbgTd+n}z)DGnDxx5=2JNlz!GD3$9FT(0$=@JYKFB`7kI2cxy{l7f*^lSSYgHAhmDs{(9"
        b"k?zZi8hVb$$*Yqt20=9!N3TibL-f)B4xABz$AE)g9Q+LsBjr#"
    )),
    "ew_stats_weighted_dropped": _decode_mutation_log((
        b"c-rk+U2oeq6n)pP;PfP+wi7#vlN!s0V0F*{T?=Gc`w%z;BVE}<DN-Y;*j=&zzDvom9mjTE*D+8-L=Z^)5YM@n_wZ73_xk$7b%$6m"
        b"mS!5LhCVkIG{iI-K=j$rl-X!N?Eq+^)xRKV!et+Hrn$5vC<a2RELV~Vn&PGYLWjWn1B?A=q@>j>vW@OzpFfK(pB{U3M@2g}{W0!("
        b"gO4<g4H1Q2eJjPgK`3y~qR%8qm9a!a1V}hyLJ+}>4Lcqoms|kx4{VwpNEqd&9;v?MmOrR^np@^r)sH#XR4{g+AyX#@Ya1;4;@61a"
        b"5=iUpq(->h)Jcewkg^{+C*u)8SX58S-DBAqt9H8}HO5n*(O`2e$yaV6z4dwQ_d3K~lSJwA0tdhYPB1@J5dQa+&#H2_xNOK=DPayK"
        b"{iuUC%kuD~<hc-bf!U~BM?lShIrls>;<S0*XDhh8ETvYt9#>(V_2+<@f#CNItZtpOgJq*EjBMckg$<CAiXjNY#sEe!@8jxPM1D;x"
        b"yr3nTXQgvjP%2=9jM2G9M-47x7zMQZiFV(=!NKt;B(I17`B*p0a~YYBOytnjTImik`Mt3i=Y1lT#Yo9z?0M%~DPDJGcVMDaoO@<~"
        b"3e+E}G(`i^1co%1EJ+};*lwUub3?hIOj0h<W*n<gKAGlf3tPrprX?8j9{T9C2UxIgYzgZ=ZYIY^&FN;cB|AOcVZQQ-c9+8KrkjhQ"
        b"9}w}owMr%Cm6%szzEsR3!D+^f0gPuMs6+$MNMnknIl~B#DU7%^^l&F?y)Kx2l;fk*8983p5T)K?P}PXaZH-X396=-vs&g6K`t^Fm"
        b"GIq}ew{9YT9+KZ%7=L%)S9WKkW~-DaWH+IXl;=V@Wn2bK_aB~++pUP4o*tJX;=qh$GgI2SZBeomIwa_Rym<Hb#m$H7ziwSk&p|eg"
        b"M>mIrC&bm0U(V5S88<5CkxxJvAkT(|%T94yEiY@SUy+}URGR&^dwZ>Ew<?*al8GvrSei`4nkN<y1@36@{LnxX#)Y9Ud_A*;HFuI&"
        b"YyxaA&wS0-(<EaPqf`gHN|P&1{+Tp6myuv;hJjrwgDC<V<N9<b%Da5}z0}vk_EcY&Q?FFCQqf99e<l?jYK0NsS0aXKX4Kw!9{X(="
        b"d--bY=y<BC-!{R#x~}?$ygiw%^tRI5N^gHeZ!a&d-i_r}gW++G4EroIloh{piIk2pmvVtV1gt>-bjVQ!Al`!ZUX@=muVj|n1;YEC"
        b"fcEmoN8{JDo7kh29`|9webmsl`wxx{0)ybpt#6fmE>|3k->Z>vml7F1eL>p*n-GG^4UUa)Nm{=b*1U^iCVb*}>E7g-07GJ)B!IU;"
        b"t47>k=-wB*o2I+*yi2ap&SfvR&Ot!xOy2BxEwAZ$_323O_cCrg@72r`CY9S-1J_KV@e8{f=YVG8sC8!W`7U6(Z%E*F!5lqujsU=s"
        b"HRtWn`yY^$I@|"
    )),
    "ew_monolith_stops_reexporting": _decode_mutation_log((
        b"c-rk-+iv4F5PjEIuzraI_?kF&5^NR-S}z)4w*j(g`w%1qP0=>H6seL_E?xBBJEZK`ah#juxUE6HM5adKoEdV?kwW!OPftz{kY&c="
        b"Tr;fMkQ>W1OEDcW`pw{sSUSRX#PC3?znH`WE{9C#noEmfe<911<w_EPGdR?@_?q$I$bucFN?J{*t@kE2U%bih6N}!BKM$vV9GjlO"
        b"Elqt%kCLdik`|qTE38lGHxy^eSfm+c0GJXXkRZk;2N6P_xL~N#uvy-a?4~d^s)mwVex+(zVTnUkYjdu#Af%yLuC^O54p@F$sUpE8"
        b"L)&}1RmA18Ndi9+D(%oA8eb77zWc6SPTJZ~bvho@*dOnWX1350edm^C=M|n-E)I}8MgyhG1Gs=)!2t6^#mV3I@jTTo7q=ymD<w?h"
        b"&JH{GW>GeG%j7L|+xu)r1ot%o8^}&(F#L`mgmNaIu{TbV=#}{19qaC1vt43+!u#1oV|G1z3inld8&hGbsGK?2A5)dzy4#wZQF{;d"
        b"<r3|Ekngv<<!oMn$a`E#86~$^6U(row9uMK%1q^80<1n{)~G^L<|2^PsVX4Vm1!uaH>f1lXqg#4g+5XlYZQGLp=i{Ff}+-dS*M}z"
        b"s*&H?k&+Es{;loQTdjJlQv;mEP3>l{gFEfoP!<ir`(s;Y(wM-Q2Bo#VyXS*)hs=BJ&Oug%EHaqzcjtU}tonb<C;7hxsolH}$-BJ("
        b"7fgb5oX*!^S~s5N{*K2pb+=rfgd2uVzV@_MI^Kf0C{iSq^>&B?{~44r_`%)e+)ARc=>dAiG>Q&a(xTpsZXu%N!agw!3t&d9G=>$6"
        b"2e29oNd^Nz4d)H>I>TUYFp-!`Si~H<f!K-WY6W8EXQE*em|xfss>l^vplDX)>n6&a_D*Xmb5<0m``YI_zf%>Zq;SK{74<jBi+_=T"
        b"g3JgqBgl*(GlI-`Kbb)V$2p9{fN6xl5|Cl4;jvV60^E~gcEhc~&9&%=mpZeFLSd&nBNSd5h*AltlvR-`Y!zWxJ%))v9qU5I=apKG"
        b"lAQFp;MNUPnRlsjv5*PZLkmm9sI^@(1)#fw4v^=#B?F3&i5_0PjPTxt)w<nwS-_n$W8Th{wob4~lCc96_kKJ2{Oi%#$?4Z~*K^@q"
        b"HuXuG6T}C|^`jpSA#pi3D&@3-n1Jf?;L_x=H(x7l?;EKPfX`Bu<sa7{uNTHG$lM@vgUk&wH^|)onaoW!A6U$#d!6#|MGGDfE(|Qp"
        b"{TXr9T8rde#<7ijPuAL>%HL&z5?+c0wGh-oPzymV1hw#1wNOYHCd+|x%CccR<-k(xu0<0(KKw>9f3q`X{>PyQeh>T}_&xA@;P=4q"
        b"Z{_!Et$>S$N~CQ1G}&4Ev;XsMY~(+>cG^?Ee?A2By#LfL+SLhwpag;v2udI*fuIC7TM1}pcv`>`8Is&!;y**7N~iDu>Nx0{K@WI@"
        b"uQ?DDOIIKZj?2xQ$1*SM0!{Erhc@!dpxy1MKzL<5N>+3`VBGE*ZF_&hweiC`dCG`*EJM!~P}Ev(^FXMnp{8zXP5pFq{CQkbGbNSa"
        b"cI4M*4i$wA-J)eTZaa_vn$M67l#EY<dGC)cU*}DNVz)o&aO<i1u(gpzx7(Z+-PZ+ezUCgA7}g`PR+o<(Rlh9@>gJ^PanHu4Np$4z"
        b"1V-a|{Gpt=F!eQq@+^(zwiw^U4^n?JV;>PWeih8!XB^1-;~qV8-)L1+;gm?U-S*)(E)VT`d%t6%$giy4PbhW|#|5zAVXKOm3yL}H"
        b"Cec5@y*m&"
    )),
    "sn_monolith_stops_reexporting": _decode_mutation_log((
        b"c-rk+T~FgU6n)RH@aBa?YMXvQ`OtJEwA;~+Gy<tG`+~r7liSuyVn?>qDLdN#KG#WTDFsS_q7@szw6$;SbFS@suATM=gVVtgF`x}i"
        b"6;K6Zt_>)NXgGoJTGND?a6-)l=t#+bK+q8vV^FE$!VoWiP(#9m;UN`Zen^E6g;E&BLen@an@-A>{w%NOQv6<;oMR8V@j?K;Q-71<"
        b"oFfz%vhbRCiPVND2m$$pERIRcwDFG|LcZ`Ah#QzB4Ft?GT@U40aKopvo@9nuR`p%Z6^$7S6r{2ftn*KL<JL&b1(0^<utvCe=~N&*"
        b"LJB+5BjppGpI6Vz)os}}neIW(rG$}#P+&48$WLw{xo~;pULFzqos6U^zTg8eW%23=p8xMMkEhDjBjtsZrHpkjx1$!|9iIEmy;kjU"
        b";5lkNVRWb%8sWSon&NLyFU_5oH~YS`5vQ#X>K+~zg!Jm_O1KU!2W+xmshu?Kg|S`&{(eZy4YQ1=aJkG>2#A#nodT}RF_@xm1@2=D"
        b"W`TJk69}?lCQKGIVu>Lkz$sK%Hx1GoGm#<)i_dze(P}kX-8uryX7$-Ymv(pSW03_hAC|V(B)EmOVAE>v6<cPGGzV$hG@6JkK{oTY"
        b"yxNn)zp;~tR?UBe(r$B^QV#n8UbxVra(Xu5^xk}$hn<|y0&Wr57}r2f&-zM9<?Vzriz6bW$?Zsp>Y+&l_=DS3zT-Qk=@D6D>NveO"
        b"DNg^6$TN(|4EJ?J$BIW(Dw;~EKw%W0f?{JpmAM9tQldq<z%7SHh>(sLx;oli@c(2Ar&^!D7&rM89#H+)A^JcWK&RVUWB{-8N)ZJ`"
        b"3pdwKK3Cg9YV8pBqUxivd*Pm)wA@SQg_>JQa3#T&1XmJVN$_0>4r5O3{!&I`$j&2nhUYydA__B(mCbF)?D|nZl9cXu7E-#Nd2x7_"
        b"5!8sxOpQ?75gOuAgQ`q;7jC^CvXl*Z%#9twUBTd9KByd58<wr#G2EWZk=C3ua=jPf6O=-asqu83s%%r%_je1d7EF18V5iV#G=e2?"
        b"M7;iA$KSpmpPvrSE^N)Eg{&K)LJ?A&`Gk*%ttY?rhzlv#GUB02AjVL!@~HnTMS5-7uBSdBKNHF%{rvv^dZyp146w=os|>Kp0RQJ1"
        b";14Cmn2u!}*-L!PN9;MidnY4lZ6gC*Kk7%y0Nd?F2DqO2^6QhQUs62x^5psNEUFunN<S<8tn{<e&&T!i%kkH5rF<q*NIZ&9@&KNq"
        b"%Gm301u(M*p8Wl|#zP7%ra`~)pA<G5+$WwrF!go@z~cMkoZV>L?K>aoPYmt7h3anRsUqgtOBY-~pv+h8;htm0s6tt4`Qg;Bk=xo8"
        b"K&6H69OoS%k#dQCDi$TKY6T5MtqnJsZAZDw`))ijJD&;H`SQNkOX;-63XCT^bKYvM2TYLGLGEa6J>G5{G@IIS@_o|(gLvgNm+qky"
        b"g7t&$?fT9y*m%+N"
    )),
}
EXACT_MUTATION_TESTS = {
    "ms_stats_cache_count_dropped": cm.MS_TESTS,
    "ew_stats_weighted_dropped": cm.EW_TESTS,
    "ew_monolith_stops_reexporting": cm.EW_TESTS,
    "sn_monolith_stops_reexporting": cm.SN_TESTS,
}

CF_MONOLITH_REEXPORT_TESTS = (
    "test_counterfactual_extraction_contract.py",
    "test_counterfactual_contract.py",
    "test_counterfactual_gap3_contract.py",
    "test_counterfactual_gap4_contract.py",
    "test_counterfactual_planner_contract.py",
    "test_counterfactual_dox_contract.py",
)
CF_MONOLITH_REEXPORT_LOG_FIXTURE = _decode_mutation_log(
    (
        b"c-qyLQEw7K5P;wBS4{fCk-"
        b"*g!V+|3Lre2dKwlr|2Z*G>o0oLyAlHI+w_$N$^PrlSYpwIpu|A74o&Rv00MFqvw&I{bIGqW@E%^Xn_?Z"
        b"<H(Ehj;1EfU0?PP@|tkIpl}bH^1MS>uf`iuH1-Qpd!QOU=%Qs2M-"
        b"wQt_Tb2(K+nu07g57d|ITVYIjOJ=(ja-"
        b"<zltGI7zWp{hZBEfOSj2kdci3SnlP2a5u=2f>vB#htG<1Au)=$!#!p_#)X&4%$bo({3k>ZT>Rd(RiZ<N"
        b"@|3y$2E|8<#JMB0MvuRMGHDu)NDQ!X`Ing590DnIB{*K>ejWQTKbvE%RiPN8ILfw*4QRgj*Q0QxdNv53"
        b"WW#hK%48rm6!h)EDkZZ(s?OZpTZPfqii#(oMU(~Qc_6&w+t>3;$E@0-"
        b"MC?IiQHCYZgsfso}zPORmw7x;@lic$8v}1nm5`Cq3+j4o1<!l99N}l&UNe9Vk(7~XLwR*4+~{jUE6ZIb"
        b"3*rb51vl|&5Slm`XNmx&84y4F+aqj4!J@msEH2UVl?rhY?U<nXOzaX6AO4<D)RqJ>Z0uDpxxTOp?0ZEO"
        b"Sl}WepEbKf8fFadhWdqdzSWQ4K&ZNT7#*U%xAjtBiJns=|&Tv3ZAA6Jt@OLMHq{bFas?KZxh{4>bv%Js"
        b"YKjLQ+WzaSo~A4uKskmhKG;Jdby%-52EeHjtfdu<7W`|X{>XLuC-MIEYfqWMm6~I{=?VLZvaLv_fnOK-"
        b"t5yl`EkBzaNk&PW9Kmg>V@>i(%jFCDMYus*(DrM3nWmqBZCaB`@v!E$Pi9(Oxq%b>6<OMx_tNP>hkSJI"
        b"Bs_nXzb9*-!2@w9JPQe`5IFQPlnvrWgljLsDPLIr+ROFe*+D47s3"
    )
)


def _change_summary_count(output, field, delta):
    summary = cm._UNITTEST_FAILED.search(output)
    if summary is None:
        raise AssertionError("expected a complete FAILED summary")
    fields, replacements = re.subn(
        rf"\b{re.escape(field)}=([0-9]+)",
        lambda match: f"{field}={int(match.group(1)) + delta}",
        summary.group(1),
        count=1,
    )
    if replacements != 1:
        raise AssertionError(f"summary does not contain exactly one {field} count")
    return output[:summary.start(1)] + fields + output[summary.end(1):]


def import_cycle_details(module, symbol, reexport, wrapper=None):
    lines = ["Traceback (most recent call last):"]
    if wrapper is not None:
        lines.append(wrapper)
    lines.extend(
        (
            reexport,
            f"ImportError: cannot import name '{symbol}' from partially initialized module "
            f"'{module}' (most likely due to a circular import)",
        )
    )
    return "\n".join(lines)


BLOCKED_CONSTITUTIONAL_DEPENDENCY = (
    "Traceback (most recent call last):\n"
    '  File "<string>", line 7, in find_spec\n'
    "self.assertEqual(proc.returncode, 0, proc.stderr)\n"
    "ImportError: blocked dependency: core.constitutional_brain"
)

MONOLITH_IMPORT_CYCLE_CASES = (
    (
        "predictive_module_pulls_monolith",
        ("test_predictive_coding_extraction_contract.py",),
        (
            (
                "ERROR: test_missing_or_empty_input_is_rejected "
                "(test_predictive_coding_extraction_contract.PredictiveCodingExtractionContractTests."
                "test_missing_or_empty_input_is_rejected)",
                import_cycle_details(
                    "core.cognitivo.predictive_coding",
                    "Prediction",
                    "from core.cognitivo.predictive_coding import Prediction, PredictionError, "
                    "RealPredictiveCodingSystem",
                ),
            ),
        ),
    ),
    (
        "cm_module_pulls_monolith",
        ("test_contextual_memory_contract.py",),
        (
            (
                "ERROR: test_pre_registered_checks_match_the_frozen_fingerprint "
                "(test_contextual_memory_contract.ContextualMemoryExtractionContractTests."
                "test_pre_registered_checks_match_the_frozen_fingerprint)",
                import_cycle_details(
                    "core.cognitivo.contextual_memory",
                    "ContextEncoder",
                    "from core.cognitivo.contextual_memory import (",
                    "RuntimeError: subprocesso falhou "
                    "(core.cognitivo.contextual_memory, seed 101)",
                ),
            ),
            (
                "FAIL: test_vector_is_identical_across_hash_seeds "
                "(test_contextual_memory_contract.ContextualMemoryFixContractTests."
                "test_vector_is_identical_across_hash_seeds)",
                import_cycle_details(
                    "core.cognitivo.contextual_memory",
                    "ContextEncoder",
                    "from core.cognitivo.contextual_memory import (",
                ),
            ),
            (
                "FAIL: test_module_imports_without_numpy_vita_or_monolith "
                "(test_contextual_memory_contract.ContextualMemoryExtractionContractTests."
                "test_module_imports_without_numpy_vita_or_monolith)",
                BLOCKED_CONSTITUTIONAL_DEPENDENCY,
            ),
        ),
    ),
    (
        "tr_module_pulls_monolith",
        ("test_temporal_reasoning_contract.py",),
        (
            (
                "ERROR: test_pre_registered_checks_match_the_frozen_fingerprint "
                "(test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests."
                "test_pre_registered_checks_match_the_frozen_fingerprint)",
                import_cycle_details(
                    "core.cognitivo.temporal_reasoning",
                    "RealTemporalReasoningEngine",
                    "from core.cognitivo.temporal_reasoning import (",
                    "RuntimeError: subprocesso falhou "
                    "(core.cognitivo.temporal_reasoning, seed 101)",
                ),
            ),
            (
                "FAIL: test_module_imports_without_numpy_vita_or_monolith "
                "(test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests."
                "test_module_imports_without_numpy_vita_or_monolith)",
                BLOCKED_CONSTITUTIONAL_DEPENDENCY,
            ),
        ),
    ),
    (
        "episodic_module_pulls_monolith",
        ("test_episodic_memory_extraction_contract.py",),
        (
            (
                "ERROR: test_empty_database_is_not_an_error "
                "(test_episodic_memory_extraction_contract.EpisodicMemoryExtractionContractTests."
                "test_empty_database_is_not_an_error)",
                import_cycle_details(
                    "core.cognitivo.episodic_memory",
                    "Episode",
                    "from core.cognitivo.episodic_memory import Episode, RealEpisodicMemory",
                ),
            ),
        ),
    ),
    (
        "mcts_module_pulls_monolith",
        ("test_mcts_planner_extraction_contract.py",),
        (
            (
                "ERROR: test_fixed_seed_plan_matches_main "
                "(test_mcts_planner_extraction_contract.MCTSPlannerExtractionContractTests."
                "test_fixed_seed_plan_matches_main)",
                import_cycle_details(
                    "core.cognitivo.mcts_planner",
                    "DEFAULT_VETOES",
                    "from core.cognitivo.mcts_planner import (",
                ),
            ),
        ),
    ),
)


class MutationClassificationContract(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cm-classification-")
        self.root = Path(self._tmp.name)
        (self.root / "mod.py").write_text(
            "def f():\n    return 1\n\ndef unused():\n    return 1\n",
            encoding="utf-8",
        )
        (self.root / "test_mod.py").write_text(
            "import unittest\nimport mod\n\n"
            "class Contract(unittest.TestCase):\n"
            "    def test_f(self):\n"
            "        self.assertEqual(mod.f(), 1)\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def mutation(self, name, needle="def f():\n    return 1", replacement="def f():\n    return 2", tests=TESTS):
        return Mutation(name, "mod.py", needle, replacement, tests)

    def completed_failure_output(self, events, summary, ran=1):
        sections = []
        for header, details in events:
            sections.append(
                f"{'=' * 70}\n{header}\n{'-' * 70}\n{details}\n{'-' * 70}\n"
            )
        plural = "" if ran == 1 else "s"
        sections.append(f"Ran {ran} test{plural} in 0.001s\n\nFAILED ({summary})\n")
        return "".join(sections)

    def sr_claims_keyerror_events(self, run_id="unit-test", scenario_ids=None, reverse=False):
        scenario_ids = scenario_ids or (
            "33fe150b-28eb-459e-a8b4-d38174036d53",
            "7fd8a6ca-89ea-4532-978c-3aab52f45345",
        )
        cases = (
            (
                "test_claim_in_outcome_is_recorded_per_scenario",
                78,
                'self.assertEqual(engine.unverified_claims[scenario.scenario_id], '
                '["DEPLOY_FIX: system_status=secure"])',
                scenario_ids[0],
            ),
            (
                "test_claims_do_not_leak_into_the_next_scenario",
                97,
                'self.assertEqual(engine.unverified_claims[first.scenario_id], '
                '["DEPLOY_FIX: system_status=secure"])',
                scenario_ids[1],
            ),
        )
        if reverse:
            cases = tuple(reversed(cases))
        events = []
        for method, line, source, scenario_id in cases:
            header = (
                f"ERROR: {method} "
                "(test_scm_review_addendum_contract.SC11ClaimsAreMarkedUnverified."
                f"{method})"
            )
            details = (
                "Traceback (most recent call last):\n"
                f'  File "/tmp/nexus-cognitivo-mutation-{run_id}/repo0/'
                f'test_scm_review_addendum_contract.py", line {line}, in {method}\n'
                f"    {source}\n"
                f"KeyError: '{scenario_id}'"
            )
            events.append((header, details))
        return tuple(events)

    def sr_claims_keyerror_output(self, run_id="unit-test", scenario_ids=None, reverse=False):
        return "..EE..........\n" + self.completed_failure_output(
            self.sr_claims_keyerror_events(run_id, scenario_ids, reverse),
            "errors=2",
            ran=14,
        )

    def module_import_cycle_output(self, case, additional_events=()):
        _, _, expected_events = case
        events = (*expected_events, *additional_events)
        failures = sum(header.startswith("FAIL:") for header, _ in events)
        errors = sum(header.startswith("ERROR:") for header, _ in events)
        counts = []
        if failures:
            counts.append(f"failures={failures}")
        if errors:
            counts.append(f"errors={errors}")
        return self.completed_failure_output(events, ", ".join(counts), ran=len(events))

    def cf_explicit_kwargs_log_events(self):
        """Seven matching ERROR blocks copied from the preserved mutant log."""
        root = "/tmp/nexus-cognitivo-mutation-o6jw6kky/repo0"
        terminal = (
            "TypeError: explore_what_if requires question= or both situation= and intervention="
        )
        core_frame = (
            f'  File "{root}/core/cognitivo/counterfactual.py", '
            "line 558, in explore_what_if"
        )

        def details(test_file, line, function, source, caret):
            return (
                "Traceback (most recent call last):\n"
                f'  File "{root}/{test_file}", line {line}, in {function}\n'
                f"    {source}\n"
                f"         {caret}\n"
                f"{core_frame}\n"
                "    raise TypeError(\n"
                f"{terminal}"
            )

        return (
            (
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='during the outage', inter='we had patched')",
                details(
                    "test_counterfactual_gap3_contract.py",
                    35,
                    "test_explicit_api_preserves_situation",
                    "out = eng.explore_what_if(situation=sit, intervention=inter)",
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='on host db-1', inter='isolate the host')",
                details(
                    "test_counterfactual_gap3_contract.py",
                    35,
                    "test_explicit_api_preserves_situation",
                    "out = eng.explore_what_if(situation=sit, intervention=inter)",
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='system vulnerable', inter='apply patch')",
                details(
                    "test_counterfactual_gap3_contract.py",
                    35,
                    "test_explicit_api_preserves_situation",
                    "out = eng.explore_what_if(situation=sit, intervention=inter)",
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='alarm firing', inter='rollback')",
                details(
                    "test_counterfactual_gap3_contract.py",
                    35,
                    "test_explicit_api_preserves_situation",
                    "out = eng.explore_what_if(situation=sit, intervention=inter)",
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_dict_sequence_and_explicit_what_if "
                "(test_counterfactual_planner_contract.CounterfactualPlannerContractTests."
                "test_dict_sequence_and_explicit_what_if)",
                details(
                    "test_counterfactual_planner_contract.py",
                    83,
                    "test_dict_sequence_and_explicit_what_if",
                    'out = eng.explore_what_if(situation="during the outage", intervention="we had patched")',
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_real_mcts_planner_is_called_on_the_documented_path "
                "(test_counterfactual_planner_contract.CounterfactualPlannerContractTests."
                "test_real_mcts_planner_is_called_on_the_documented_path)",
                details(
                    "test_counterfactual_planner_contract.py",
                    192,
                    "test_real_mcts_planner_is_called_on_the_documented_path",
                    'sc = eng.explore_what_if(situation="system vulnerable", intervention="APPLY_PATCH")',
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_explore_what_if_preserves_intervention "
                "(test_counterfactual_dox_contract.CounterfactualDoContractTests."
                "test_explore_what_if_preserves_intervention)",
                details(
                    "test_counterfactual_dox_contract.py",
                    205,
                    "test_explore_what_if_preserves_intervention",
                    'out = eng.explore_what_if(situation="system vulnerable", intervention="APPLY_PATCH")',
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
        )

    def confirmed_mutation_signature_cases(self):
        unrelated_error = (
            "ERROR: test_unrelated (test_unrelated.Contract.test_unrelated)",
            "Traceback (most recent call last):\nRuntimeError: unrelated",
        )
        return (
            (
                "vk_dc_query_none_canonical_vetoed",
                (
                    "test_red_pr156_veto_names.py",
                    "test_veto_key_precedence_contract.py",
                    "test_scm_counterfactual_second_review_contract.py",
                    "test_decision_cycle_review_contract.py",
                ),
                "ERROR: test_proposal_that_does_not_canonicalize_is_not_vetoed_by_it "
                "(test_veto_key_precedence_contract.DecisionCycleVetoTests."
                "test_proposal_that_does_not_canonicalize_is_not_vetoed_by_it)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/core/cognitivo/decision_cycle.py", line 217, in _decide\n'
                '    blocked[key] = rejects[canonical]\nKeyError: None',
                (),
                "errors=1",
                1,
            ),
            (
                "vk_lookup_non_str_hashed",
                (
                    "test_red_pr156_veto_names.py",
                    "test_veto_key_precedence_contract.py",
                    "test_scm_counterfactual_second_review_contract.py",
                    "test_decision_cycle_review_contract.py",
                    "test_red_pr157_pearl.py",
                ),
                "ERROR: test_veto_lookup_nao_chama_hash_de_nao_str "
                "(test_red_pr157_pearl.S3EntradaNaoStrNaoChamaMetodoDoChamador."
                "test_veto_lookup_nao_chama_hash_de_nao_str)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/core/cognitivo/action_effects.py", line 98, in veto_lookup\n'
                '    if action in vetoes:\n'
                '  File "/tmp/tree/test_red_pr157_pearl.py", line 127, in __hash__\n'
                '    raise RuntimeError("__hash__ chamado em candidato não-str")\n'
                'RuntimeError: __hash__ chamado em candidato não-str',
                (),
                "errors=1",
                1,
            ),
            (
                "vk_non_str_accepted",
                (
                    "test_red_pr156_veto_names.py",
                    "test_veto_key_precedence_contract.py",
                    "test_scm_counterfactual_second_review_contract.py",
                    "test_decision_cycle_review_contract.py",
                ),
                "ERROR: test_veto_key_contrato "
                "(test_red_pr156_veto_names.C3C6Chave.test_veto_key_contrato)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/core/cognitivo/action_effects.py", line 67, in veto_key\n'
                '    text = unicodedata.normalize("NFKC", str.__str__(name))\n'
                "TypeError: descriptor '__str__' requires a 'str' object but received a 'NoneType'",
                (),
                "errors=1",
                1,
            ),
            (
                "episodic_search_rejects_non_string_query",
                ("test_episodic_like_literal_contract.py",),
                "FAIL: test_el1_invalid_query_with_zero_limit_raises_before_sql "
                "(test_episodic_like_literal_contract.EpisodicZeroLimitValidationContractTests."
                "test_el1_invalid_query_with_zero_limit_raises_before_sql) (query=1.5)",
                'Traceback (most recent call last):\n'
                '    with self.assertRaisesRegex(TypeError, "query must be a string"):\n'
                "AssertionError: TypeError not raised",
                (unrelated_error,),
                "failures=1, errors=1",
                2,
            ),
            (
                "episodic_search_rejects_boolean_and_non_integer_limit",
                (
                    "test_episodic_memory_search_limits_contract.py",
                    "test_episodic_memory_extraction_contract.py",
                ),
                "FAIL: test_invalid_limits_are_rejected_and_zero_returns_empty "
                "(test_episodic_memory_extraction_contract.EpisodicMemoryExtractionContractTests."
                "test_invalid_limits_are_rejected_and_zero_returns_empty) (limit=True)",
                "Traceback (most recent call last):\n"
                "    with self.subTest(limit=bad), self.assertRaises(TypeError):\n"
                "AssertionError: TypeError not raised",
                (unrelated_error,),
                "failures=1, errors=1",
                2,
            ),
            (
                "predictive_level_type_unchecked",
                ("test_predictive_level_weight_contract.py",),
                "FAIL: test_non_integer_levels_are_not_stored "
                "(test_predictive_level_weight_contract.PredictiveLevelContractTests."
                "test_non_integer_levels_are_not_stored) (level=1)",
                'Traceback (most recent call last):\n'
                '    with self.assertRaisesRegex(TypeError, "prediction level must be an int"):\n'
                "AssertionError: TypeError not raised",
                (unrelated_error,),
                "failures=1, errors=1",
                2,
            ),
            (
                "sr_claim_items_dropped",
                ("test_scm_review_addendum_contract.py",),
                "FAIL: test_forged_claim_stays_out_of_verified_state_and_is_structured "
                "(test_scm_review_addendum_contract.SC13VerifiedStateIsSeparate."
                "test_forged_claim_stays_out_of_verified_state_and_is_structured) (k=18)",
                'Traceback (most recent call last):\n'
                '    self.assertEqual(result.claim_items, [{"action": action, "key": "system_status"...\n'
                "AssertionError: Lists differ: [] != [{'action': 'FIXVLZHFTMN', 'key': 'system_status', "
                "'value': 'stable', 'source': 'free_text', 'confidence': None}]",
                (unrelated_error,),
                "failures=1, errors=1",
                2,
            ),
            (
                "cf_plausibility_empty_uses_length",
                ("test_counterfactual_plausibility_contract.py",),
                "FAIL: test_empty_intervention_is_floor_even_with_support "
                "(test_counterfactual_plausibility_contract.CounterfactualPlausibilityContractTests."
                "test_empty_intervention_is_floor_even_with_support) (intervention='', graph=True)",
                "Traceback (most recent call last):\n"
                "    _close(self, score, 0.1)\n"
                "AssertionError: False is not true : 0.6499999999999999",
                (unrelated_error,),
                "failures=1, errors=1",
                2,
            ),
            (
                "sc_declare_accepts_non_dict",
                cm.SC_TESTS,
                "ERROR: test_invalid_arguments "
                "(test_scm_schema_contract.SC3DeclaredChannelTests.test_invalid_arguments)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/test_scm_schema_contract.py", line 127, in test_invalid_arguments\n'
                '    cr.declare_intervention("A", [])\n'
                '  File "/tmp/tree/core/cognitivo/causal_world_model.py", line 107, in declare_intervention\n'
                '    for key, value in effects.items():\n'
                '                      ^^^^^^^^^^^^^\n'
                "AttributeError: 'list' object has no attribute 'items'",
                (),
                "errors=1",
                1,
            ),
            (
                "p1c_cmp_nonmapping_accepted",
                cm.P1C_TESTS,
                "ERROR: test_custom_and_disabled_vetoes_and_no_mutation "
                "(test_mcts_p1c_contract.B1AllowedFuturesTests."
                "test_custom_and_disabled_vetoes_and_no_mutation)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/test_mcts_p1c_contract.py", line 131, in test_custom_and_disabled_vetoes_and_no_mutation\n'
                '    _compare(sequences, vetoes=["IGNORE_ALERT"])\n'
                '  File "/tmp/tree/test_mcts_p1c_contract.py", line 43, in _compare\n'
                '    return mp.compare_allowed_futures(_wm(), sequences, **kwargs)\n'
                '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 49, in _veto_table\n'
                '    for name, reason in vetoes.items():\n'
                'AttributeError: \'list\' object has no attribute \'items\'',
                (),
                "errors=1",
                1,
            ),
            (
                "scm_cf_observation_type_unchecked",
                cm.SCM_CF_TESTS,
                "ERROR: test_n5_wrong_types "
                "(test_scm_counterfactual_contract.NegativeInputTests.test_n5_wrong_types)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/test_scm_counterfactual_contract.py", line 328, in test_n5_wrong_types\n'
                '    scm().counterfactual_outcome(["system_status"], [], [])\n'
                '  File "/tmp/tree/core/cognitivo/scm_counterfactual.py", line 161, in counterfactual_outcome\n'
                '    evidence = _canonical_observation(observed)\n'
                '  File "/tmp/tree/core/cognitivo/scm_counterfactual.py", line 95, in _canonical_observation\n'
                '    for key, value in observed.items():\n'
                '                      ^^^^^^^^^^^^^\n'
                'AttributeError: \'list\' object has no attribute \'items\'',
                (),
                "errors=1",
                1,
            ),
            (
                "mcts_guard_goal_none",
                cm.MCTS_INPUT,
                "ERROR: test_missing_goal_rejected_with_value_error "
                "(test_mcts_planner_input_contract.MCTSPlannerPlanContractTests."
                "test_missing_goal_rejected_with_value_error)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/test_mcts_planner_input_contract.py", line 63, '
                'in test_missing_goal_rejected_with_value_error\n'
                '    self._rejects(ValueError, "goal", goal=None)\n'
                '  File "/tmp/tree/test_mcts_planner_input_contract.py", line 58, in _rejects\n'
                '    self.planner.plan(**args)\n'
                '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 525, in plan\n'
                '    raise TypeError("goal must be a string")\n'
                'TypeError: goal must be a string',
                (
                    (
                        "ERROR: test_missing_goal_is_rejected "
                        "(test_mcts_planner_extraction_contract."
                        "MCTSPlannerExtractionContractTests.test_missing_goal_is_rejected)",
                        'Traceback (most recent call last):\n'
                        '  File "/tmp/tree/test_mcts_planner_extraction_contract.py", line 86, '
                        "in test_missing_goal_is_rejected\n"
                        '    _plan(goal=None)\n'
                        '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 525, in plan\n'
                        '    raise TypeError("goal must be a string")\n'
                        'TypeError: goal must be a string',
                    ),
                ),
                "errors=2",
                2,
            ),
            (
                "mcts_guard_exploration_zero_allowed",
                cm.MCTS_INPUT,
                "ERROR: test_valid_constructor_values_accepted "
                "(test_mcts_planner_input_contract.MCTSPlannerConstructorContractTests."
                "test_valid_constructor_values_accepted)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/test_mcts_planner_input_contract.py", line 46, '
                'in test_valid_constructor_values_accepted\n'
                '    planner = RealMCTSPlanner(exploration_constant=0, max_depth=1)\n'
                '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 207, in __init__\n'
                '    raise ValueError("exploration_constant must be non-negative")\n'
                'ValueError: exploration_constant must be non-negative',
                (),
                "errors=1",
                21,
            ),
            (
                "mcts_guard_iterations_zero_allowed",
                cm.MCTS_INPUT,
                "ERROR: test_zero_iterations_and_empty_goal_still_accepted "
                "(test_mcts_planner_input_contract.MCTSPlannerPlanContractTests."
                "test_zero_iterations_and_empty_goal_still_accepted)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/test_mcts_planner_input_contract.py", line 78, '
                'in test_zero_iterations_and_empty_goal_still_accepted\n'
                '    self.assertEqual(self.planner.plan("secure", max_iterations=0).iterations_run, 0)\n'
                '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 529, in plan\n'
                '    raise ValueError("max_iterations must be non-negative")\n'
                'ValueError: max_iterations must be non-negative',
                (
                    (
                        "ERROR: test_zero_iterations_and_empty_goal_still_accepted "
                        "(test_mcts_planner_extraction_contract.MCTSPlannerExtractionContractTests."
                        "test_zero_iterations_and_empty_goal_still_accepted)",
                        'Traceback (most recent call last):\n'
                        '  File "/tmp/tree/test_mcts_planner_extraction_contract.py", line 103, '
                        'in test_zero_iterations_and_empty_goal_still_accepted\n'
                        '    self.assertEqual(_plan(iterations=0)["iterations_run"], 0)\n'
                        '  File "/tmp/tree/test_mcts_planner_extraction_contract.py", line 55, in _plan\n'
                        '    result = _module().RealMCTSPlanner(**kwargs).plan(goal, max_iterations=iterations)\n'
                        '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 529, in plan\n'
                        '    raise ValueError("max_iterations must be non-negative")\n'
                        'ValueError: max_iterations must be non-negative',
                    ),
                ),
                "errors=2",
                21,
            ),
            (
                "mcts_filters_non_string_actions",
                cm.MCTS_INPUT,
                "ERROR: test_non_string_items_are_ignored_and_valid_string_is_preserved "
                "(test_mcts_available_actions_contract.MCTSAvailableActionsContractTests."
                "test_non_string_items_are_ignored_and_valid_string_is_preserved)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/test_mcts_available_actions_contract.py", line 22, '
                'in test_non_string_items_are_ignored_and_valid_string_is_preserved\n'
                '    result = planner.plan(\n'
                '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 565, in plan\n'
                '    return self._run_plan(goal, initial_state, allowed, max_iterations, start_time, vetoed)\n'
                '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 595, in _run_plan\n'
                '    selected = self._expand(selected)\n'
                '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 300, in _expand\n'
                '    new_state = self._apply_action(node.state, action)\n'
                '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 410, in _apply_action\n'
                '    effects = self._action_effects.get(action) or self._plan_effects.get(action, {})\n'
                "TypeError: unhashable type: 'dict'",
                (
                    (
                        "FAIL: test_non_string_only_items_do_not_become_actions "
                        "(test_mcts_available_actions_contract.MCTSAvailableActionsContractTests."
                        "test_non_string_only_items_do_not_become_actions)",
                        'Traceback (most recent call last):\n'
                        '  File "/tmp/tree/test_mcts_available_actions_contract.py", line 40, '
                        'in test_non_string_only_items_do_not_become_actions\n'
                        '    self.assertEqual(result.best_action_sequence, [])\n'
                        'AssertionError: Lists differ: [None] != []\n'
                        'First extra element 0:\n'
                        'None\n'
                        '- [None]\n'
                        '+ []',
                    ),
                ),
                "failures=1, errors=1",
                21,
            ),
        )

    def mcts_goal_type_error_output(
        self,
        *,
        header=(
            "ERROR: test_non_string_goal_rejected "
            "(test_mcts_planner_input_contract.MCTSPlannerPlanContractTests.test_non_string_goal_rejected)"
        ),
        frame='  File "/tmp/project/core/cognitivo/mcts_planner.py", line 375, in _get_initial_state',
        exception="AttributeError: 'int' object has no attribute 'lower'",
        ran_line="Ran 1 test in 0.001s",
        summary="FAILED (errors=1)",
        additional_events=(),
    ):
        events = "".join(f"{event}\n" for event in additional_events)
        return (
            f"{header}\n"
            "Traceback (most recent call last):\n"
            '  File "/tmp/project/test_mcts_planner_input_contract.py", line 66, '
            "in test_non_string_goal_rejected\n"
            '    self._rejects(TypeError, "goal", goal=42)\n'
            f"{frame}\n"
            "    goal_lower = goal.lower()\n"
            f"{exception}\n"
            "----------------------------------------------------------------------\n"
            f"{events}"
            f"{ran_line}\n\n"
            f"{summary}\n"
        )

    def test_known_extractor_crashes_remain_harness_failures(self):
        cases = (
            (
                "cm_stats_dimensions_dropped",
                ("test_contextual_memory_contract.py",),
                "test_contextual_memory_contract.ContextualMemoryHarnessNegativeContractTests",
                "test_wrong_golden_fails_cm6_and_exits_1",
                "contextual_memory_source_text",
                "_CM_END",
                7,
                26,
            ),
            (
                "sn_stats_avg_floor_two",
                ("test_semantic_networks_contract.py",),
                "test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests",
                "test_wrong_golden_fails_sn6_and_exits_1",
                "semantic_networks_source_text",
                "_SN_END",
                4,
                18,
            ),
            (
                "sn_stats_avg_only_active",
                ("test_semantic_networks_contract.py",),
                "test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests",
                "test_wrong_golden_fails_sn6_and_exits_1",
                "semantic_networks_source_text",
                "_SN_END",
                4,
                18,
            ),
            (
                "tr_stats_relations_zero",
                ("test_temporal_reasoning_contract.py",),
                "test_temporal_reasoning_contract.TemporalReasoningHarnessNegativeContractTests",
                "test_wrong_golden_fails_tr6_and_exits_1",
                "temporal_reasoning_source_text",
                "_TR_END",
                4,
                19,
            ),
        )
        outputs = {}
        for name, tests, test_class, test_name, frame, marker, errors, ran in cases:
            with self.subTest(name=name):
                details = (
                    "Traceback (most recent call last):\n"
                    f'  File "/tmp/repo/tools/cognitivo_eval.py", line 5101, in {frame}\n'
                    f"    end = src.index({marker}, idx) + len({marker})\n"
                    "ValueError: substring not found"
                )
                events = [
                    (f"ERROR: {test_name} ({test_class}.{test_name})", details),
                    *(
                        (
                            f"ERROR: test_other_{index} (test_mod.Other.test_other_{index})",
                            details,
                        )
                        for index in range(1, errors)
                    ),
                ]
                output = self.completed_failure_output(events, f"errors={errors}", ran=ran)
                outputs[name] = output
                with mock.patch.object(cm, "run_tests", return_value=(1, output)) as run:
                    result = cm.evaluate_mutation(self.root, self.mutation(name, tests=tests))
                run.assert_called_once()
                self.assertEqual(result["status"], "harness_failure")

        name, tests, *_ = cases[0]
        output = outputs[name]
        controls = (
            ("extractor-crash", tests, output),
            (name, ("test_mod.py",), output),
            (name, tests, output.replace("tools/cognitivo_eval.py", "tools/other.py")),
            (name, tests, output.replace("src.index(_CM_END, idx)", "src.index(_OTHER_END, idx)")),
            (name, tests, output.replace("ValueError: substring not found", "ValueError: unrelated")),
            (name, tests, output.replace("FAILED (errors=7)", "FAILED (failures=1, errors=7)")),
        )
        for control_name, control_tests, control in controls:
            with self.subTest(name=control_name, tests=control_tests, control=control):
                self.assertEqual(
                    cm._classify_test_result(1, control, control_name, control_tests),
                    "inconclusive",
                )

    def test_harness_failure_rejects_an_independent_error_block(self):
        name = "cm_stats_dimensions_dropped"
        tests = ("test_contextual_memory_contract.py",)
        registered_header = (
            "ERROR: test_wrong_golden_fails_cm6_and_exits_1 "
            "(test_contextual_memory_contract.ContextualMemoryHarnessNegativeContractTests."
            "test_wrong_golden_fails_cm6_and_exits_1)"
        )
        extractor_details = (
            "Traceback (most recent call last):\n"
            '  File "/tmp/repo/tools/cognitivo_eval.py", line 5101, '
            "in contextual_memory_source_text\n"
            "    end = src.index(_CM_END, idx) + len(_CM_END)\n"
            "ValueError: substring not found"
        )
        unrelated_error = (
            "ERROR: test_independent_failure (test_mod.Independent.test_independent_failure)",
            "Traceback (most recent call last):\nRuntimeError: independent failure",
        )
        output = self.completed_failure_output(
            ((registered_header, extractor_details), unrelated_error), "errors=2", ran=2
        )

        self.assertEqual(
            cm._classify_test_result(1, output, name, tests),
            "inconclusive",
        )

    def test_completed_assertion_failure_is_a_kill(self):
        result = cm.evaluate_mutation(self.root, self.mutation("assertion-kill"))
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("FAILED (failures=1)", result["output_tail"])
        self.assertEqual(result["status"], "killed")

    def test_completed_success_is_a_survivor(self):
        result = cm.evaluate_mutation(
            self.root,
            self.mutation("survivor", "def unused():\n    return 1", "def unused():\n    return 2"),
        )
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("Ran 1 test", result["output_tail"])
        self.assertIn("OK", result["output_tail"])
        self.assertEqual(result["status"], "survived")

    def test_ok_summary_accepts_only_known_nonnegative_unique_counts(self):
        valid_summaries = (
            "OK",
            "OK (skipped=0)",
            "OK (skipped=1)",
            "OK (expected failures=2)",
            "OK (skipped=1, expected failures=2)",
            "OK (expected failures=0, skipped=0)",
        )
        for summary in valid_summaries:
            with self.subTest(summary=summary):
                output = f"Ran 2 tests in 0.001s\n\n{summary}\n"
                self.assertEqual(cm._classify_test_result(0, output), "survived")

        invalid_summaries = (
            "OK (failures=1)",
            "OK (errors=0)",
            "OK (unexpected successes=1)",
            "OK (mystery=1)",
            "OK (skipped=nope)",
            "OK (skipped=-1)",
            "OK (skipped=1,)",
            "OK (skipped=1, skipped=2)",
            "OK (expected failures=1, expected failures=2)",
            "OK ()",
        )
        for summary in invalid_summaries:
            with self.subTest(summary=summary):
                output = f"Ran 2 tests in 0.001s\n\n{summary}\n"
                self.assertEqual(cm._classify_test_result(0, output), "inconclusive")

    def test_ok_requires_one_positive_ran_summary_before_ok(self):
        outputs = (
            "Ran 0 tests in 0.001s\n\nOK\n",
            "OK\nRan 1 test in 0.001s\n",
            "Ran 1 test in 0.001s\nRan 1 test in 0.001s\n\nOK\n",
        )
        for output in outputs:
            with self.subTest(output=output):
                self.assertEqual(cm._classify_test_result(0, output), "inconclusive")

    def test_ok_rejects_an_additional_malformed_ok_line(self):
        outputs = (
            "Ran 1 test in 0.001s\n\nOK\nOK (skipped=1\n",
            "Ran 1 test in 0.001s\n\nOK (skipped=1)\nOK (expected failures=\n",
        )
        for output in outputs:
            with self.subTest(output=output):
                self.assertEqual(cm._classify_test_result(0, output), "inconclusive")

    def test_ok_counters_are_not_bounded_by_ran_count(self):
        output = "Ran 1 test in 0.001s\n\nOK (skipped=2, expected failures=3)\n"
        self.assertEqual(cm._classify_test_result(0, output), "survived")

    def test_timeout_is_inconclusive(self):
        with mock.patch.object(cm, "run_tests", return_value=(124, "timeout após 180s")):
            result = cm.evaluate_mutation(self.root, self.mutation("timeout"))
        self.assertEqual((result["status"], result["exit_code"]), ("inconclusive", 124))

    def test_syntax_error_is_inconclusive(self):
        result = cm.evaluate_mutation(
            self.root,
            self.mutation("syntax-error", "def unused():", "def unused(:"),
        )
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("SyntaxError", result["output_tail"])
        self.assertEqual(result["status"], "inconclusive")

    def test_mixed_assertion_and_error_output_is_inconclusive(self):
        output = (
            "Traceback (most recent call last):\nValueError: unrelated\n"
            "Ran 2 tests in 0.001s\n\nFAILED (failures=1, errors=1)\n"
        )
        with mock.patch.object(cm, "run_tests", return_value=(1, output)):
            result = cm.evaluate_mutation(self.root, self.mutation("mixed"))
        self.assertEqual(result["status"], "inconclusive")

    def test_errors_without_harness_signature_are_inconclusive(self):
        output = "ERROR: test_f (test_mod.Contract.test_f)\nRan 1 test in 0.001s\n\nFAILED (errors=1)\n"
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_sc11_claim_keyerror_pair_kills_only_the_two_exact_mutants(self):
        output = self.sr_claims_keyerror_output(
            "varying-path-20261206",
            ("a00f0d1c-0d82-4d29-9655-e3c7ddcae86b", "ff9d88f9-753f-4fed-93e5-06050dd9af82"),
        )
        tests = ("test_scm_review_addendum_contract.py",)
        for mutation_name in ("sr_claims_not_recorded", "sr_claims_not_collected"):
            with self.subTest(mutation=mutation_name):
                self.assertEqual(
                    cm._classify_test_result(1, output, mutation_name, tests),
                    "killed",
                )
        self.assertEqual(
            cm._classify_test_result(
                1, output, "sr_claims_stale_across_scenarios", tests
            ),
            "inconclusive",
        )

    def test_sc11_claim_keyerror_pair_rejects_unexpected_prelude_text(self):
        output = self.sr_claims_keyerror_output("unexpected-prelude")
        candidate = output.replace(
            "..EE..........\n",
            "..EE..........\nunexpected harness diagnostic\n",
            1,
        )
        self.assertEqual(
            cm._classify_test_result(
                1,
                candidate,
                "sr_claims_not_recorded",
                ("test_scm_review_addendum_contract.py",),
            ),
            "inconclusive",
        )

    def test_sc11_claim_keyerror_pair_rejects_changed_or_incomplete_evidence(self):
        output = self.sr_claims_keyerror_output("baseline")
        tests = ("test_scm_review_addendum_contract.py",)
        unrelated_error = (
            "ERROR: test_extra (test_unrelated.Contract.test_extra)",
            "Traceback (most recent call last):\nRuntimeError: extra error",
        )
        changed_uuid = output.replace(
            "KeyError: '33fe150b-28eb-459e-a8b4-d38174036d53'",
            "KeyError: 'not-a-scenario-id'",
            1,
        )
        changed_source = output.replace(
            "engine.unverified_claims[scenario.scenario_id]",
            "engine.unverified_claims.get(scenario.scenario_id)",
            1,
        )
        changed_test_path = output.replace(
            "test_scm_review_addendum_contract.py\", line 78",
            "test_other_contract.py\", line 78",
            1,
        )
        extra_error_output = "..EEE.........\n" + self.completed_failure_output(
            (*self.sr_claims_keyerror_events("extra"), unrelated_error), "errors=3", ran=14
        )
        extra_failure_output = "..EEF.........\n" + self.completed_failure_output(
            (*self.sr_claims_keyerror_events("extra"), (
                "FAIL: test_extra (test_unrelated.Contract.test_extra)",
                "Traceback (most recent call last):\nAssertionError: extra failure",
            )),
            "errors=2, failures=1",
            ran=14,
        )
        one_event_output = "..E...........\n" + self.completed_failure_output(
            (self.sr_claims_keyerror_events("extra")[0],), "errors=1", ran=14
        )
        controls = (
            ("wrong mutation", output, "sr_claims_stale_across_scenarios", tests),
            ("wrong suite", output, "sr_claims_not_recorded", ("test_other.py",)),
            ("reordered events", self.sr_claims_keyerror_output("reverse", reverse=True), "sr_claims_not_recorded", tests),
            ("changed UUID error", changed_uuid, "sr_claims_not_recorded", tests),
            ("changed test source", changed_source, "sr_claims_not_recorded", tests),
            ("wrong test file path", changed_test_path, "sr_claims_not_recorded", tests),
            ("extra error event", extra_error_output, "sr_claims_not_recorded", tests),
            ("extra assertion failure", extra_failure_output, "sr_claims_not_recorded", tests),
            ("one event omitted", one_event_output, "sr_claims_not_recorded", tests),
            ("summary count changed", output.replace("errors=2", "errors=1", 1), "sr_claims_not_recorded", tests),
            ("summary has extra field", output.replace("FAILED (errors=2)", "FAILED (errors=2, failures=0)"), "sr_claims_not_recorded", tests),
            ("Ran count changed", output.replace("Ran 14 tests", "Ran 13 tests", 1), "sr_claims_not_recorded", tests),
            ("progress line missing", output.split("\n", 1)[1], "sr_claims_not_recorded", tests),
            ("truncation marker", output.replace("..EE..........\n", "...[TRUNCATED: evidence omitted]...\n", 1), "sr_claims_not_recorded", tests),
            ("summary missing", output[: output.index("Ran 14 tests")], "sr_claims_not_recorded", tests),
            ("transcript tail added", output + "runner output continued\n", "sr_claims_not_recorded", tests),
        )
        for label, candidate, mutation_name, mutation_tests in controls:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, mutation_name, mutation_tests),
                    "inconclusive",
                )

    def test_confirmed_mutation_signatures_require_exact_name_tests_and_complete_counts(self):
        for name, tests, header, details, extra_events, summary, ran in self.confirmed_mutation_signature_cases():
            with self.subTest(name=name):
                events = ((header, details),) + extra_events
                output = self.completed_failure_output(events, summary, ran=ran)
                with mock.patch.object(cm, "run_tests", return_value=(1, output)) as run:
                    result = cm.evaluate_mutation(self.root, self.mutation(name, tests=tests))
                run.assert_called_once()
                self.assertEqual(run.call_args.args[1], tests)
                self.assertEqual(result["status"], "killed")

    def test_sc_declare_non_dict_error_requires_exact_contract_evidence(self):
        name, tests, header, details, _, _, _ = next(
            case for case in self.confirmed_mutation_signature_cases()
            if case[0] == "sc_declare_accepts_non_dict"
        )
        exact = self.completed_failure_output(((header, details),), "errors=1", ran=1)
        unrelated_error = (
            "ERROR: test_unrelated (test_unrelated.Contract.test_unrelated)",
            "Traceback (most recent call last):\nRuntimeError: unrelated",
        )
        controls = (
            ("wrong mutation", exact, "sc_declare_blank_action", tests),
            ("wrong tests", exact, name, tests[:-1]),
            ("different argument", exact.replace('cr.declare_intervention("A", [])', 'cr.declare_intervention("A", {})'), name, tests),
            ("different frame", exact.replace("in declare_intervention", "in helper"), name, tests),
            ("different exception", exact.replace("AttributeError: 'list' object has no attribute 'items'", "TypeError: effects deve ser dict"), name, tests),
            (
                "additional unrelated error",
                self.completed_failure_output(
                    ((header, details), unrelated_error), "errors=2", ran=2
                ),
                name,
                tests,
            ),
        )
        for label, candidate, mutation_name, mutation_tests in controls:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, mutation_name, mutation_tests),
                    "inconclusive",
                )

    def test_p1c_and_scm_type_errors_require_exact_contract_evidence(self):
        cases = {
            case[0]: case
            for case in self.confirmed_mutation_signature_cases()
            if case[0]
            in {"p1c_cmp_nonmapping_accepted", "scm_cf_observation_type_unchecked"}
        }
        unrelated_error = (
            "ERROR: test_unrelated (test_unrelated.Contract.test_unrelated)",
            "Traceback (most recent call last):\nRuntimeError: unrelated",
        )

        for name, tests, header, details, _, _, _ in cases.values():
            with self.subTest(mutation=name):
                exact = self.completed_failure_output(((header, details),), "errors=1", ran=1)
                if name == "p1c_cmp_nonmapping_accepted":
                    changed_argument = '_compare(sequences, vetoes={"IGNORE_ALERT": "x"})'
                    changed_frame = "in _other_helper"
                    original_frame = "in _veto_table"
                else:
                    changed_argument = 'scm().counterfactual_outcome(["system_status"], {}, [])'
                    changed_frame = "in _other_helper"
                    original_frame = "in _canonical_observation"

                controls = (
                    ("wrong mutation", exact, "sc_declare_accepts_non_dict", tests),
                    ("wrong test list", exact, name, ("test_unrelated.py",)),
                    ("different test", exact.replace("test_n5_wrong_types", "test_other")
                     if name == "scm_cf_observation_type_unchecked"
                     else exact.replace("test_custom_and_disabled_vetoes_and_no_mutation", "test_other"),
                     name, tests),
                    ("different argument", exact.replace(
                        '_compare(sequences, vetoes=["IGNORE_ALERT"])'
                        if name == "p1c_cmp_nonmapping_accepted"
                        else 'scm().counterfactual_outcome(["system_status"], [], [])',
                        changed_argument,
                    ), name, tests),
                    ("different frame", exact.replace(original_frame, changed_frame), name, tests),
                    ("different exception", exact.replace(
                        "AttributeError: 'list' object has no attribute 'items'",
                        "TypeError: invalid mapping",
                    ), name, tests),
                    (
                        "additional unrelated error",
                        self.completed_failure_output(
                            ((header, details), unrelated_error), "errors=2", ran=2
                        ),
                        name,
                        tests,
                    ),
                )
                for label, candidate, mutation_name, mutation_tests in controls:
                    with self.subTest(mutation=name, control=label):
                        self.assertEqual(
                            cm._classify_test_result(
                                1, candidate, mutation_name, mutation_tests
                            ),
                            "inconclusive",
                        )

    def test_known_signature_rejects_nearby_mutant_test_and_failure_controls(self):
        name, tests, header, details, _, _, _ = self.confirmed_mutation_signature_cases()[3]
        target_only = self.completed_failure_output(((header, details),), "failures=1")
        controls = (
            ("nearby_mutation", tests, target_only),
            (name, ("test_mod.py",), target_only),
            (
                name,
                tests,
                self.completed_failure_output(
                    ((header, details.replace("TypeError not raised", "ValueError not raised")),),
                    "failures=1",
                ),
            ),
            (
                name,
                tests,
                self.completed_failure_output(
                    ((header.replace("EpisodicZeroLimitValidationContractTests", "NearbyTests"), details),),
                    "failures=1",
                ),
            ),
            (name, tests, self.completed_failure_output(((header, details),), "failures=2")),
            (name, tests, target_only.replace("Ran 1 test in", "Ran 0 tests in")),
        )
        for control_name, control_tests, output in controls:
            with self.subTest(name=control_name, tests=control_tests, output=output):
                self.assertEqual(
                    cm._classify_test_result(1, output, control_name, control_tests), "inconclusive"
                )

    def test_harness_error_signature_is_inconclusive_not_a_kill(self):
        output = (
            'ERROR: test_f (test_mod.Contract.test_f)\n'
            'Traceback (most recent call last):\n'
            '  File "tools/cognitivo_eval.py", line 64, in _extract\n'
            '    idx = src.index(_CM_END, idx)\n'
            'ValueError: substring not found\n'
            '----------------------------------------------------------------------\n'
            'Ran 1 test in 0.001s\n\n'
            'FAILED (errors=1)\n'
        )
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_confirmed_mcts_goal_type_contract_error_is_a_kill(self):
        for summary in ("FAILED (errors=1)", "FAILED (errors=1, failures=0)"):
            with self.subTest(summary=summary):
                output = self.mcts_goal_type_error_output(summary=summary)
                with mock.patch.object(cm, "run_tests", return_value=(1, output)) as run:
                    result = cm.evaluate_mutation(
                        self.root, self.mutation("mcts_guard_goal_type", tests=cm.MCTS_INPUT)
                    )
                run.assert_called_once()
                self.assertEqual(result["status"], "killed")

    def test_mcts_goal_type_error_requires_exact_mutation_test_frame_and_signature(self):
        wrong_test = (
            "ERROR: test_other_goal_rejected "
            "(test_mcts_planner_input_contract.MCTSPlannerPlanContractTests.test_other_goal_rejected)"
        )
        wrong_frame = '  File "/tmp/project/core/cognitivo/other.py", line 375, in _get_initial_state'
        wrong_function = (
            '  File "/tmp/project/core/cognitivo/mcts_planner.py", line 375, in _build_initial_state'
        )
        controls = (
            ("other_mutation", self.mcts_goal_type_error_output()),
            ("mcts_guard_goal_type", self.mcts_goal_type_error_output(header=wrong_test)),
            ("mcts_guard_goal_type", self.mcts_goal_type_error_output(frame=wrong_frame)),
            ("mcts_guard_goal_type", self.mcts_goal_type_error_output(frame=wrong_function)),
            (
                "mcts_guard_goal_type",
                self.mcts_goal_type_error_output(exception="TypeError: goal must be str"),
            ),
        )
        for name, output in controls:
            with self.subTest(name=name, output=output):
                with mock.patch.object(cm, "run_tests", return_value=(1, output)):
                    result = cm.evaluate_mutation(
                        self.root,
                        self.mutation(name, tests=cm.MCTS_INPUT if name == "mcts_guard_goal_type" else TESTS),
                    )
                self.assertEqual(result["status"], "inconclusive")

    def test_mcts_goal_none_requires_both_direct_contract_errors(self):
        name, tests, header, details, extra_events, summary, ran = next(
            case for case in self.confirmed_mutation_signature_cases()
            if case[0] == "mcts_guard_goal_none"
        )
        exact = self.completed_failure_output(
            ((header, details),) + extra_events, summary, ran=ran
        )
        unrelated_error = (
            "ERROR: test_unrelated (test_unrelated.Contract.test_unrelated)",
            "Traceback (most recent call last):\nRuntimeError: unrelated",
        )
        first_only = self.completed_failure_output(
            ((header, details),), "errors=1", ran=1
        )
        impossible_ran = exact.replace("Ran 2 tests in", "Ran 1 test in")
        duplicated_first = self.completed_failure_output(
            ((header, details), (header, details)), "errors=2", ran=2
        )
        with mock.patch.object(cm, "run_tests", return_value=(1, exact)):
            result = cm.evaluate_mutation(self.root, self.mutation(name, tests=tests))
        self.assertEqual(result["status"], "killed")

        controls = (
            ("wrong mutation", exact, "mcts_guard_goal_type", tests),
            ("wrong test list", exact, name, tests[:-1]),
            ("different argument", exact.replace("goal=None", "goal={}", 1), name, tests),
            ("different test", exact.replace(
                "ERROR: test_missing_goal_is_rejected", "ERROR: test_other_goal", 1
            ), name, tests),
            ("different frame", exact.replace("in plan", "in helper", 1), name, tests),
            (
                "different exception",
                exact.replace("TypeError: goal must be a string", "TypeError: wrong goal"),
                name,
                tests,
            ),
            ("missing second signature", first_only, name, tests),
            ("Ran count below distinct test events", impossible_ran, name, tests),
            ("duplicated first instead of second", duplicated_first, name, tests),
            (
                "additional unrelated error",
                self.completed_failure_output(
                    ((header, details),) + extra_events + (unrelated_error,),
                    "errors=3",
                    ran=3,
                ),
                name,
                tests,
            ),
        )
        for label, candidate, mutation_name, mutation_tests in controls:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, mutation_name, mutation_tests),
                    "inconclusive",
                )
        with mock.patch.object(
            cm, "_parse_unittest_count", side_effect=[2, ValueError("too many digits")]
        ):
            self.assertEqual(
                cm._classify_test_result(1, exact, name, tests),
                "inconclusive",
            )

    def test_mcts_exploration_zero_requires_exact_contract_error(self):
        name, tests, header, details, extra_events, summary, ran = next(
            case for case in self.confirmed_mutation_signature_cases()
            if case[0] == "mcts_guard_exploration_zero_allowed"
        )
        exact = self.completed_failure_output(
            ((header, details),) + extra_events, summary, ran=ran
        )
        unrelated_error = (
            "ERROR: test_unrelated (test_unrelated.Contract.test_unrelated)",
            "Traceback (most recent call last):\nRuntimeError: unrelated",
        )
        controls = (
            ("wrong mutation", exact, "mcts_guard_exploration_finite", tests),
            ("wrong test list", exact, name, tests[:-1]),
            (
                "different constructor argument",
                exact.replace(
                    "exploration_constant=0, max_depth=1",
                    "exploration_constant=1.4, max_depth=1",
                    1,
                ),
                name,
                tests,
            ),
            (
                "different test",
                exact.replace("test_valid_constructor_values_accepted", "test_other_values", 1),
                name,
                tests,
            ),
            ("different frame", exact.replace("in __init__", "in helper", 1), name, tests),
            (
                "different exception",
                exact.replace(
                    "ValueError: exploration_constant must be non-negative",
                    "ValueError: another constraint",
                    1,
                ),
                name,
                tests,
            ),
            ("zero Ran", exact.replace("Ran 21 tests in", "Ran 0 tests in", 1), name, tests),
            (
                "duplicate event",
                self.completed_failure_output(
                    ((header, details), (header, details)), "errors=2", ran=22
                ),
                name,
                tests,
            ),
            (
                "additional unrelated error",
                self.completed_failure_output(
                    ((header, details), unrelated_error), "errors=2", ran=22
                ),
                name,
                tests,
            ),
        )
        self.assertEqual(
            cm._classify_test_result(1, exact, name, tests),
            "killed",
        )
        for label, candidate, mutation_name, mutation_tests in controls:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, mutation_name, mutation_tests),
                    "inconclusive",
                )

    def test_mcts_iterations_zero_requires_both_direct_contract_errors(self):
        name, tests, header, details, extra_events, summary, ran = next(
            case for case in self.confirmed_mutation_signature_cases()
            if case[0] == "mcts_guard_iterations_zero_allowed"
        )
        exact = self.completed_failure_output(
            ((header, details),) + extra_events, summary, ran=ran
        )
        unrelated_error = (
            "ERROR: test_unrelated (test_unrelated.Contract.test_unrelated)",
            "Traceback (most recent call last):\nRuntimeError: unrelated",
        )
        first_only = self.completed_failure_output(((header, details),), "errors=1", ran=1)
        second_only = self.completed_failure_output(extra_events, "errors=1", ran=1)
        duplicated_first = self.completed_failure_output(
            ((header, details), (header, details)), "errors=2", ran=2
        )
        reordered_details = details.replace(
            '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 529, in plan\n'
            '    raise ValueError("max_iterations must be non-negative")',
            '    raise ValueError("max_iterations must be non-negative")\n'
            '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 529, in plan',
            1,
        )
        reordered_traceback = exact.replace(details, reordered_details, 1)
        controls = (
            ("wrong mutation", exact, "mcts_guard_iterations_negative", tests),
            ("wrong test list", exact, name, tests[:-1]),
            (
                "different input call in first test",
                exact.replace("max_iterations=0", "max_iterations=1", 1),
                name,
                tests,
            ),
            (
                "different input call in extraction test",
                exact.replace("_plan(iterations=0)", "_plan(iterations=1)", 1),
                name,
                tests,
            ),
            (
                "different first test",
                exact.replace("test_zero_iterations_and_empty_goal_still_accepted", "test_other", 1),
                name,
                tests,
            ),
            (
                "different extraction test",
                exact.replace(
                    "test_mcts_planner_extraction_contract.MCTSPlannerExtractionContractTests.",
                    "test_other_extraction.OtherTests.",
                    1,
                ),
                name,
                tests,
            ),
            ("different source frame", exact.replace("in plan", "in helper", 1), name, tests),
            (
                "different exception",
                exact.replace(
                    "ValueError: max_iterations must be non-negative",
                    "ValueError: other iteration limit",
                    1,
                ),
                name,
                tests,
            ),
            ("missing extraction signature", first_only, name, tests),
            ("missing plan signature", second_only, name, tests),
            ("duplicated first instead of second", duplicated_first, name, tests),
            ("traceback markers out of order", reordered_traceback, name, tests),
            ("Ran below distinct error count", exact.replace("Ran 21 tests in", "Ran 1 test in", 1), name, tests),
            (
                "additional unrelated error",
                self.completed_failure_output(
                    ((header, details),) + extra_events + (unrelated_error,),
                    "errors=3",
                    ran=22,
                ),
                name,
                tests,
            ),
        )
        self.assertEqual(cm._classify_test_result(1, exact, name, tests), "killed")
        for label, candidate, mutation_name, mutation_tests in controls:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, mutation_name, mutation_tests),
                    "inconclusive",
                )
        with mock.patch.object(
            cm, "_parse_unittest_count", side_effect=[2, ValueError("too many digits")]
        ):
            self.assertEqual(
                cm._classify_test_result(1, exact, name, tests),
                "inconclusive",
            )

    def test_mcts_iterations_zero_accepts_explicit_zero_failures_count(self):
        name, tests, header, details, extra_events, summary, ran = next(
            case for case in self.confirmed_mutation_signature_cases()
            if case[0] == "mcts_guard_iterations_zero_allowed"
        )
        exact = self.completed_failure_output(
            ((header, details),) + extra_events, summary, ran=ran
        )
        explicit_zero_failures = exact.replace(
            "FAILED (errors=2)", "FAILED (errors=2, failures=0)", 1
        )
        self.assertEqual(
            cm._classify_test_result(1, explicit_zero_failures, name, tests),
            "killed",
        )

    def test_mcts_non_string_actions_requires_both_direct_contract_events(self):
        name, tests, header, details, extra_events, summary, ran = next(
            case for case in self.confirmed_mutation_signature_cases()
            if case[0] == "mcts_filters_non_string_actions"
        )
        exact = self.completed_failure_output(
            ((header, details),) + extra_events, summary, ran=ran
        )
        unrelated_error = (
            "ERROR: test_unrelated (test_unrelated.Contract.test_unrelated)",
            "Traceback (most recent call last):\nRuntimeError: unrelated",
        )
        error_only = self.completed_failure_output(((header, details),), "errors=1", ran=1)
        failure_only = self.completed_failure_output(extra_events, "failures=1", ran=1)
        duplicate_error = self.completed_failure_output(
            ((header, details), (header, details)), "errors=2", ran=2
        )
        duplicate_failure = self.completed_failure_output(
            (extra_events[0], extra_events[0]), "failures=2", ran=2
        )
        reordered_error_details = details.replace(
            '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 410, in _apply_action\n'
            '    effects = self._action_effects.get(action) or self._plan_effects.get(action, {})',
            '    effects = self._action_effects.get(action) or self._plan_effects.get(action, {})\n'
            '  File "/tmp/tree/core/cognitivo/mcts_planner.py", line 410, in _apply_action',
            1,
        )
        reordered_error_traceback = exact.replace(details, reordered_error_details, 1)
        unrelated_failure = (
            "FAIL: test_unrelated (test_unrelated.Contract.test_unrelated)",
            "Traceback (most recent call last):\nAssertionError: unrelated",
        )
        controls = (
            ("wrong mutation", exact, "mcts_filters_string_actions", tests),
            ("wrong test list", exact, name, tests[:-1]),
            ("only unhashable-container error", error_only, name, tests),
            ("only non-string action assertion", failure_only, name, tests),
            ("duplicate ERROR instead of FAIL", duplicate_error, name, tests),
            ("duplicate FAIL instead of ERROR", duplicate_failure, name, tests),
            ("traceback markers out of order", reordered_error_traceback, name, tests),
            (
                "different exception",
                exact.replace("TypeError: unhashable type: 'dict'", "TypeError: other", 1),
                name,
                tests,
            ),
            (
                "different assertion value",
                exact.replace("AssertionError: Lists differ: [None] != []", "AssertionError: other", 1),
                name,
                tests,
            ),
            (
                "different failure test",
                exact.replace("test_non_string_only_items_do_not_become_actions", "test_other", 1),
                name,
                tests,
            ),
            ("Ran below distinct event count", exact.replace("Ran 21 tests in", "Ran 1 test in", 1), name, tests),
            (
                "additional unrelated error",
                self.completed_failure_output(
                    ((header, details),) + extra_events + (unrelated_error,),
                    "failures=1, errors=2",
                    ran=22,
                ),
                name,
                tests,
            ),
            (
                "additional unrelated failure",
                self.completed_failure_output(
                    ((header, details),) + extra_events + (unrelated_failure,),
                    "failures=2, errors=1",
                    ran=22,
                ),
                name,
                tests,
            ),
        )
        self.assertEqual(cm._classify_test_result(1, exact, name, tests), "killed")
        for label, candidate, mutation_name, mutation_tests in controls:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, mutation_name, mutation_tests),
                    "inconclusive",
                )
        with mock.patch.object(
            cm,
            "_parse_unittest_count",
            side_effect=[1, 1, ValueError("too many digits")],
        ):
            self.assertEqual(
                cm._classify_test_result(1, exact, name, tests),
                "inconclusive",
            )

    def test_mcts_goal_type_error_rejects_multiple_errors_and_mixed_counts(self):
        second_error = (
            "ERROR: test_other (test_other.Contract.test_other)\n"
            "Traceback (most recent call last):\n"
            "RuntimeError: unrelated\n"
            "----------------------------------------------------------------------"
        )
        multiple_errors = self.mcts_goal_type_error_output(
            ran_line="Ran 2 tests in 0.001s",
            summary="FAILED (errors=2)",
            additional_events=(second_error,),
        )
        mixed_counts = self.mcts_goal_type_error_output(summary="FAILED (errors=1, failures=1)")
        for output in (multiple_errors, mixed_counts):
            with self.subTest(output=output):
                with mock.patch.object(cm, "run_tests", return_value=(1, output)):
                    result = cm.evaluate_mutation(
                        self.root, self.mutation("mcts_guard_goal_type", tests=cm.MCTS_INPUT)
                    )
                self.assertEqual(result["status"], "inconclusive")

    def test_mcts_goal_type_error_rejects_malformed_or_duplicate_summaries(self):
        malformed = (
            "FAILED (errors=1, failures=oops)",
            "FAILED (errors=1, errors=1)",
            "FAILED (errors=1, retries=1)",
        )
        outputs = [self.mcts_goal_type_error_output(summary=summary) for summary in malformed]
        outputs.append(self.mcts_goal_type_error_output() + "FAILED (errors=1)\n")
        for output in outputs:
            with self.subTest(output=output):
                with mock.patch.object(cm, "run_tests", return_value=(1, output)):
                    result = cm.evaluate_mutation(
                        self.root, self.mutation("mcts_guard_goal_type", tests=cm.MCTS_INPUT)
                    )
                self.assertEqual(result["status"], "inconclusive")

    def test_unexpected_exit_code_with_failed_summary_is_inconclusive(self):
        output = "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n"
        self.assertEqual(cm._classify_test_result(2, output), "inconclusive")

    def test_unexpected_exit_code_with_harness_signature_is_inconclusive(self):
        output = (
            'File "tools/cognitivo_eval.py", line 64, in _extract\n'
            '    idx = src.index(_CM_END, idx)\n'
            'ValueError: substring not found\n'
            'Ran 1 test in 0.001s\n\nFAILED (errors=1)\n'
        )
        self.assertEqual(cm._classify_test_result(2, output), "inconclusive")

    def test_completed_assertion_failure_with_skipped_test_is_a_kill(self):
        output = "Ran 2 tests in 0.001s\n\nFAILED (failures=1, skipped=1)\n"
        with mock.patch.object(cm, "run_tests", return_value=(1, output)):
            result = cm.evaluate_mutation(self.root, self.mutation("assertion-and-skip"))
        self.assertEqual(result["exit_code"], 1)
        self.assertIn("FAILED (failures=1, skipped=1)", result["output_tail"])
        self.assertEqual(result["status"], "killed")

    def test_completed_assertion_failure_with_expected_failures_is_a_kill(self):
        output = "Ran 3 tests in 0.001s\n\nFAILED (failures=1, expected failures=2)\n"
        with mock.patch.object(cm, "run_tests", return_value=(1, output)):
            result = cm.evaluate_mutation(self.root, self.mutation("assertion-and-expected-failures"))
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["status"], "killed")

    def test_expected_failures_without_assertion_failure_are_not_a_kill(self):
        output = "Ran 2 tests in 0.001s\n\nFAILED (expected failures=2)\n"
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_documented_module_import_cycles_are_kills_for_exact_mutation_and_tests(self):
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, _ = case
            output = self.module_import_cycle_output(case)
            with self.subTest(name=name):
                self.assertEqual(cm._classify_test_result(1, output, name, tests), "killed")

    def test_module_import_cycle_accepts_the_matching_python_source_suffix(self):
        for name, tests, events in MONOLITH_IMPORT_CYCLE_CASES:
            altered_events = []
            for header, details in events:
                import_line = next(
                    (
                        line
                        for line in details.splitlines()
                        if line.startswith("ImportError: cannot import name '")
                    ),
                    None,
                )
                if import_line is not None:
                    module_name = import_line.split("'")[3]
                    source_path = module_name.replace(".", "/") + ".py"
                    details = details.replace(
                        import_line,
                        f"{import_line} (/tmp/mutation-copy/{source_path})",
                        1,
                    )
                altered_events.append((header, details))
            output = self.module_import_cycle_output((name, tests, tuple(altered_events)))
            with self.subTest(name=name):
                self.assertEqual(cm._classify_test_result(1, output, name, tests), "killed")

    def test_module_import_cycle_requires_exact_mutation_name_and_test_tuple(self):
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, _ = case
            output = self.module_import_cycle_output(case)
            with self.subTest(name=name, mismatch="mutation"):
                self.assertEqual(
                    cm._classify_test_result(1, output, f"{name}_other", tests),
                    "inconclusive",
                )
            with self.subTest(name=name, mismatch="tests"):
                self.assertEqual(
                    cm._classify_test_result(1, output, name, ("test_unrelated_contract.py",)),
                    "inconclusive",
                )

    def test_module_import_cycle_requires_terminal_import_error(self):
        trailing_content = (
            "\nRuntimeError: trailing output",
            "\nTraceback (most recent call last):\nRuntimeError: trailing output",
        )
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, events = case
            import_event_indexes = [
                index
                for index, (_, details) in enumerate(events)
                if "ImportError: cannot import name '" in details
            ]
            self.assertTrue(import_event_indexes, name)
            for index in import_event_indexes:
                for trailing in trailing_content:
                    altered_events = list(events)
                    header, details = altered_events[index]
                    altered_events[index] = (header, details + trailing)
                    output = self.module_import_cycle_output(
                        (name, tests, tuple(altered_events))
                    )
                    with self.subTest(name=name, event=index, trailing=trailing):
                        self.assertEqual(
                            cm._classify_test_result(1, output, name, tests),
                            "inconclusive",
                        )

    def test_blocked_constitutional_dependency_requires_terminal_import_error(self):
        blocked_error = "ImportError: blocked dependency: core.constitutional_brain"
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, events = case
            for index, (header, details) in enumerate(events):
                if blocked_error not in details:
                    continue
                altered_events = list(events)
                altered_events[index] = (header, details + "\nRuntimeError: trailing output")
                output = self.module_import_cycle_output(
                    (name, tests, tuple(altered_events))
                )
                with self.subTest(name=name, event=index):
                    self.assertEqual(
                        cm._classify_test_result(1, output, name, tests),
                        "inconclusive",
                    )

    def test_module_import_cycle_rejects_an_independent_error_or_failure_block(self):
        unrelated_events = (
            (
                "ERROR: test_unrelated (test_unrelated_contract.UnrelatedTests.test_unrelated)",
                "Traceback (most recent call last):\nRuntimeError: unrelated failure",
            ),
            (
                "FAIL: test_unrelated (test_unrelated_contract.UnrelatedTests.test_unrelated)",
                "Traceback (most recent call last):\nAssertionError: unrelated failure",
            ),
        )
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, _ = case
            for event in unrelated_events:
                output = self.module_import_cycle_output(case, (event,))
                with self.subTest(name=name, event=event[0]):
                    self.assertEqual(
                        cm._classify_test_result(1, output, name, tests),
                        "inconclusive",
                    )

    def test_module_import_cycle_requires_exact_import_identity_and_terminal_blocked_error(self):
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, events = case
            for index, (header, details) in enumerate(events):
                replacements = []
                if "ImportError: cannot import name '" in details:
                    replacements.append(
                        (
                            "wrong_symbol",
                            "ImportError: cannot import name '",
                            "ImportError: cannot import name 'Other",
                        )
                    )
                blocked_error = "ImportError: blocked dependency: core.constitutional_brain"
                if blocked_error in details:
                    replacements.extend(
                        (
                            (
                                "wrong_dependency",
                                blocked_error,
                                "ImportError: blocked dependency: core.other",
                            ),
                            (
                                "nonterminal_dependency",
                                blocked_error,
                                blocked_error + "\nRuntimeError: trailing output",
                            ),
                        )
                    )
                for label, old, new in replacements:
                    altered_events = list(events)
                    altered_events[index] = (header, details.replace(old, new, 1))
                    altered_case = (name, tests, tuple(altered_events))
                    with self.subTest(name=name, event=index, mismatch=label):
                        output = self.module_import_cycle_output(altered_case)
                        self.assertEqual(
                            cm._classify_test_result(1, output, name, tests),
                            "inconclusive",
                        )

    def test_log_derived_unexpected_success_summaries_are_kills_with_exact_events(self):
        for name, events, ran_line, summary in UNEXPECTED_SUCCESS_LOG_FIXTURES:
            with self.subTest(mutation=name):
                output = "\n".join((*events, ran_line, "", summary, ""))
                self.assertEqual(cm._classify_test_result(1, output), "killed")

    def test_unexpected_success_only_is_not_a_kill(self):
        event = UNEXPECTED_SUCCESS_LOG_FIXTURES[0][1][-2]
        output = "\n".join(
            (event, "Ran 1 test in 0.001s", "", "FAILED (unexpected successes=1)", "")
        )
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_unexpected_success_event_count_mismatch_is_inconclusive(self):
        _, events, ran_line, _ = UNEXPECTED_SUCCESS_LOG_FIXTURES[0]
        summaries = (
            "FAILED (failures=8, expected failures=1, unexpected successes=2)",
            "FAILED (failures=9, expected failures=1, unexpected successes=1)",
            "FAILED (failures=9, expected failures=1)",
        )
        for summary in summaries:
            with self.subTest(summary=summary):
                output = "\n".join((*events, ran_line, "", summary, ""))
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_independent_error_event_prevents_unexpected_success_kill(self):
        _, events, ran_line, _ = UNEXPECTED_SUCCESS_LOG_FIXTURES[0]
        output = "\n".join(
            (
                *events,
                INDEPENDENT_ERROR_LOG_HEADER,
                ran_line,
                "",
                "FAILED (failures=9, errors=1, expected failures=1, unexpected successes=2)",
                "",
            )
        )
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_independent_error_event_prevents_generic_failure_kill(self):
        output = (
            "FAIL: test_assertion (test_example.ExampleTests.test_assertion)\n"
            "ERROR: test_independent (test_example.ExampleTests.test_independent)\n"
            "Ran 2 tests in 0.001s\n\nFAILED (failures=1, errors=0)\n"
        )
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_missing_or_duplicate_failure_summary_is_inconclusive(self):
        outputs = (
            "Ran 1 test in 0.001s\n",
            "Ran 1 test in 0.001s\n\nFAILED (failures=1)\nFAILED (failures=1)\n",
            "Ran 1 test in 0.001s\nRan 1 test in 0.001s\n\nFAILED (failures=1)\n",
        )
        for output in outputs:
            with self.subTest(output=output):
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_failed_summary_requires_one_positive_ran_before_failed(self):
        outputs = (
            "Ran 0 tests in 0.001s\n\nFAILED (failures=1)\n",
            "FAILED (failures=1)\nRan 1 test in 0.001s\n",
        )
        for output in outputs:
            with self.subTest(output=output):
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_failed_summary_rejects_an_additional_malformed_ran_line(self):
        output = "Ran 1 test in 0.001s\nRan 1 test in invalids\n\nFAILED (failures=1)\n"
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_failed_summary_rejects_additional_malformed_failed_lines(self):
        outputs = (
            "Ran 1 test in 0.001s\n\nFAILED (failures=1)\nFAILED (failures=oops)\n",
            "Ran 1 test in 0.001s\n\nFAILED (failures=1)\nFAILED summary unavailable\n",
            "Ran 1 test in 0.001s\n\nFAILED (failures=1)\nFAILED (errors=\n",
        )
        for output in outputs:
            with self.subTest(output=output):
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_failure_count_is_not_bounded_by_ran_count(self):
        output = "Ran 1 test in 0.001s\n\nFAILED (failures=3)\n"
        self.assertEqual(cm._classify_test_result(1, output), "killed")

    def test_unparseably_long_failure_count_is_inconclusive(self):
        output = f"Ran 1 test in 0.001s\n\nFAILED (failures={'9' * 5000})\n"
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_failure_count_parser_error_is_inconclusive(self):
        output = "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n"
        class ControlledIntMeta(type):
            def __instancecheck__(cls, instance):
                return isinstance(instance, int)

        class ControlledInt(metaclass=ControlledIntMeta):
            def __new__(cls, value):
                raise ValueError("controlled parse failure")

        with mock.patch.object(cm, "int", ControlledInt, create=True):
            result = cm._classify_test_result(1, output)
        self.assertEqual(result, "inconclusive")

    def test_exit_124_with_partial_failed_summary_is_inconclusive(self):
        partial_output = "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n"
        with mock.patch.object(cm, "run_tests", return_value=(124, partial_output)):
            result = cm.evaluate_mutation(self.root, self.mutation("timeout-with-partial-summary"))
        self.assertEqual((result["status"], result["exit_code"]), ("inconclusive", 124))

    def test_failure_summary_rejects_duplicate_malformed_and_unknown_counts(self):
        for fields in (
            "failures=1, failures=2",
            "failures=1, skipped=nope",
            "failures=1, retries=1",
            "failures=1, expected failures=1, expected failures=2",
            "failures=1, expected failures=oops",
        ):
            with self.subTest(fields=fields):
                output = f"Ran 3 tests in 0.001s\n\nFAILED ({fields})\n"
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_non_matching_needle_stays_not_applied(self):
        result = cm.evaluate_mutation(
            self.root,
            self.mutation("not-applied", "needle-absent", "replacement"),
        )
        self.assertEqual((result["status"], result["matches"]), ("not_applied", 0))

    def test_cf_what_if_skips_compare_is_killed_only_by_exact_complete_signature(self):
        name = "cf_what_if_skips_compare"
        tests = ("test_counterfactual_extraction_contract.py",)
        root = "/tmp/nexus-cognitivo-mutation-test/repo0"
        header = (
            "ERROR: test_golden_sha_matches_main_measurement "
            "(test_counterfactual_extraction_contract.CounterfactualExtractionContractTests."
            "test_golden_sha_matches_main_measurement)"
        )
        details = (
            "Traceback (most recent call last):\n"
            f'  File "{root}/test_counterfactual_extraction_contract.py", line 128, '
            "in test_golden_sha_matches_main_measurement\n"
            "    self.assertEqual(golden_sha(_module()), GOLDEN_SHA256)\n"
            f'  File "{root}/test_counterfactual_extraction_contract.py", line 102, in golden_sha\n'
            "    json.dumps(golden_payload(mod), sort_keys=True, default=str).encode()\n"
            f'  File "{root}/test_counterfactual_extraction_contract.py", line 72, '
            "in golden_payload\n"
            '    what = eng.explore_what_if("What if we isolate the host?")\n'
            f'  File "{root}/core/cognitivo/counterfactual.py", line 569, in explore_what_if\n'
            '    "insights": comparison.insights_learned,\n'
            "AttributeError: 'CounterfactualScenario' object has no attribute 'insights_learned'"
        )
        output = self.completed_failure_output(((header, details),), "errors=1", ran=4)

        with mock.patch.object(cm, "run_tests", return_value=(1, output)) as run:
            result = cm.evaluate_mutation(self.root, self.mutation(name, tests=tests))
        run.assert_called_once()
        self.assertEqual(run.call_args.args[1], tests)
        self.assertEqual(result["status"], "killed")

        unrelated_error = (
            "ERROR: test_independent (test_unrelated.Contract.test_independent)",
            "Traceback (most recent call last):\nRuntimeError: unrelated",
        )
        unrelated_failure = (
            "FAIL: test_independent (test_unrelated.Contract.test_independent)",
            "Traceback (most recent call last):\nAssertionError: unrelated",
        )
        reordered_details = details.replace(
            "    json.dumps(golden_payload(mod), sort_keys=True, default=str).encode()\n"
            f'  File "{root}/test_counterfactual_extraction_contract.py", line 72, '
            "in golden_payload\n"
            '    what = eng.explore_what_if("What if we isolate the host?")\n',
            '    what = eng.explore_what_if("What if we isolate the host?")\n'
            f'  File "{root}/test_counterfactual_extraction_contract.py", line 72, '
            "in golden_payload\n"
            "    json.dumps(golden_payload(mod), sort_keys=True, default=str).encode()\n",
            1,
        )
        missing_golden_sha_frame = details.replace(
            f'  File "{root}/test_counterfactual_extraction_contract.py", line 102, in golden_sha\n',
            "",
            1,
        )
        missing_golden_payload_frame = details.replace(
            f'  File "{root}/test_counterfactual_extraction_contract.py", line 72, in golden_payload\n',
            "",
            1,
        )
        unexpected_success = output.replace(
            "Ran 4 tests in 0.001s\n\nFAILED (errors=1)\n",
            "UNEXPECTED SUCCESS: test_independent (test_unrelated.Contract.test_independent)\n"
            "Ran 4 tests in 0.001s\n\nFAILED (errors=1, unexpected successes=1)\n",
        )
        controls = (
            ("wrong mutation name", output, name + "_other", tests),
            ("wrong test tuple", output, name, ()),
            (
                "different contract test",
                output.replace("test_golden_sha_matches_main_measurement", "test_nearby", 1),
                name,
                tests,
            ),
            (
                "different what-if call",
                output.replace("What if we isolate the host?", "What if?", 1),
                name,
                tests,
            ),
            (
                "different implementation frame",
                output.replace("/core/cognitivo/counterfactual.py", "/core/cognitivo/other.py", 1),
                name,
                tests,
            ),
            (
                "different terminal exception",
                output.replace("CounterfactualScenario", "OutcomeComparison", 1),
                name,
                tests,
            ),
            ("wrong Ran count", output.replace("Ran 4 tests", "Ran 3 tests", 1), name, tests),
            (
                "extra summary field",
                output.replace("errors=1", "errors=1, skipped=1", 1),
                name,
                tests,
            ),
            (
                "duplicate target error",
                self.completed_failure_output(((header, details), (header, details)), "errors=2", ran=5),
                name,
                tests,
            ),
            (
                "additional unrelated error",
                self.completed_failure_output(
                    ((header, details), unrelated_error), "errors=2", ran=5
                ),
                name,
                tests,
            ),
            (
                "additional assertion failure",
                self.completed_failure_output(
                    ((header, details), unrelated_failure),
                    "errors=1, failures=1",
                    ran=5,
                ),
                name,
                tests,
            ),
            ("unexpected success", unexpected_success, name, tests),
            (
                "missing golden_sha frame",
                self.completed_failure_output(
                    ((header, missing_golden_sha_frame),), "errors=1", ran=4
                ),
                name,
                tests,
            ),
            (
                "missing golden_payload frame",
                self.completed_failure_output(
                    ((header, missing_golden_payload_frame),), "errors=1", ran=4
                ),
                name,
                tests,
            ),
            (
                "missing direct source marker",
                self.completed_failure_output(
                    ((header, details.replace('    "insights": comparison.insights_learned,\n', "")),),
                    "errors=1",
                    ran=4,
                ),
                name,
                tests,
            ),
            (
                "missing unittest summaries",
                output[: output.index("Ran 4 tests")],
                name,
                tests,
            ),
            (
                "out-of-order traceback evidence",
                self.completed_failure_output(((header, reordered_details),), "errors=1", ran=4),
                name,
                tests,
            ),
        )
        for label, candidate, mutation_name, mutation_tests in controls:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, mutation_name, mutation_tests),
                    "inconclusive",
                )

    def test_cf_explicit_kwargs_mutation_applies_once_and_stays_valid_python(self):
        entries = [m for m in cm.MUTATIONS if m.name == "cf_explicit_kwargs_ignored"]
        self.assertEqual(len(entries), 1)
        mutation = entries[0]
        target = cm.ROOT / mutation.target
        source = target.read_text(encoding="utf-8")
        self.assertEqual(source.count(mutation.needle), 1)

        mutated = source.replace(mutation.needle, mutation.replacement, 1)
        self.assertNotEqual(mutated, source)
        self.assertEqual(mutated.count(mutation.needle), 0)
        compile(mutated, str(target), "exec")

    def test_cf_explicit_kwargs_repeated_signature_with_omission_is_inconclusive(self):
        events = self.cf_explicit_kwargs_log_events()
        repeated_with_omission = (*events[:-1], events[0])
        output = self.completed_failure_output(repeated_with_omission, "errors=7", ran=46)
        self.assertEqual(
            cm._classify_test_result(
                1,
                output,
                "cf_explicit_kwargs_ignored",
                cm.CF_TESTS,
            ),
            "inconclusive",
        )

    def test_cf_explicit_kwargs_logged_failure_is_a_kill_only_for_exact_signature(self):
        events = self.cf_explicit_kwargs_log_events()
        output = self.completed_failure_output(events, "errors=7", ran=46)
        with mock.patch.object(cm, "run_tests", return_value=(1, output)) as run:
            result = cm.evaluate_mutation(
                self.root,
                self.mutation("cf_explicit_kwargs_ignored", tests=cm.CF_TESTS),
            )
        run.assert_called_once()
        self.assertEqual(run.call_args.args[1], cm.CF_TESTS)
        self.assertEqual(result["status"], "killed")

        unrelated_events = (
            (
                "ERROR: test_independent (test_unrelated.Contract.test_independent)",
                "Traceback (most recent call last):\nRuntimeError: unrelated",
            ),
            (
                "FAIL: test_independent (test_unrelated.Contract.test_independent)",
                "Traceback (most recent call last):\nAssertionError: unrelated",
            ),
        )
        controls = (
            (
                "wrong mutation name",
                "cf_explicit_kwargs_ignored_other",
                cm.CF_TESTS,
                output,
            ),
            (
                "wrong test tuple",
                "cf_explicit_kwargs_ignored",
                cm.CF_TESTS[:-1],
                output,
            ),
            (
                "changed terminal exception",
                "cf_explicit_kwargs_ignored",
                cm.CF_TESTS,
                output.replace(
                    "TypeError: explore_what_if requires question= or both situation= and intervention=",
                    "ValueError: explore_what_if requires question= or both situation= and intervention=",
                ),
            ),
            (
                "changed implementation frame",
                "cf_explicit_kwargs_ignored",
                cm.CF_TESTS,
                output.replace(
                    "/core/cognitivo/counterfactual.py",
                    "/core/cognitivo/other.py",
                    1,
                ),
            ),
            (
                "event-count mismatch",
                "cf_explicit_kwargs_ignored",
                cm.CF_TESTS,
                output.replace("FAILED (errors=7)", "FAILED (errors=6)"),
            ),
        )
        for label, name, tests, candidate in controls:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, name, tests),
                    "inconclusive",
                )

        for event in unrelated_events:
            with self.subTest(control=event[0]):
                events_with_unrelated = (*events, event)
                failures = int(event[0].startswith("FAIL:"))
                summary = "errors=8, failures=1" if failures else "errors=8"
                candidate = self.completed_failure_output(
                    events_with_unrelated,
                    summary,
                    ran=47,
                )
                self.assertEqual(
                    cm._classify_test_result(
                        1,
                        candidate,
                        "cf_explicit_kwargs_ignored",
                        cm.CF_TESTS,
                    ),
                    "inconclusive",
                )

    def test_python_311_inspect_install_prefix_is_normalized_only(self):
        local_inspect = (
            "/home/ubuntu/.local/share/uv/python/"
            "cpython-3.11.16-linux-x86_64-gnu/lib/python3.11/inspect.py"
        )
        ci_inspect = (
            "/opt/hostedtoolcache/Python/3.11.18/x64/"
            "lib/python3.11/inspect.py"
        )
        for name in ("ew_monolith_stops_reexporting", "sn_monolith_stops_reexporting"):
            tests = EXACT_MUTATION_TESTS[name]
            output = EXACT_MUTATION_LOG_FIXTURES[name]
            with self.subTest(mutation=name, control="CI interpreter prefix"):
                self.assertIn(local_inspect, output)
                portable = output.replace(local_inspect, ci_inspect)
                self.assertEqual(
                    cm._classify_test_result(1, portable, name, tests),
                    "killed",
                )

            unobserved_prefix = output.replace(
                local_inspect,
                "/opt/other/Python/3.11.18/x64/lib/python3.11/inspect.py",
                1,
            )
            inline_path = output.replace(
                "Traceback (most recent call last):",
                f'Traceback (most recent call last):  File "{ci_inspect}"',
                1,
            )
            for label, candidate in (
                ("unobserved inspect.py prefix", unobserved_prefix),
                ("inspect.py path outside frame line", inline_path),
            ):
                with self.subTest(mutation=name, control=label):
                    self.assertEqual(
                        cm._classify_test_result(1, candidate, name, tests),
                        "inconclusive",
                    )

            changed_inspect_line, inspect_replacements = re.subn(
                r'(?m)(  File "[^"\r\n]+/lib/python3\.11/inspect\.py", line )([0-9]+)',
                lambda match: match.group(1) + str(int(match.group(2)) + 1),
                output,
                count=1,
            )
            self.assertEqual(inspect_replacements, 1)
            project_frame, project_replacements = re.subn(
                r'(?m)(  File "[^"\r\n]+/tools/cognitivo_eval\.py", line )([0-9]+)',
                lambda match: match.group(1) + str(int(match.group(2)) + 1),
                output,
                count=1,
            )
            self.assertEqual(project_replacements, 1)
            for label, candidate in (
                ("changed inspect.py line", changed_inspect_line),
                ("changed project frame line", project_frame),
            ):
                with self.subTest(mutation=name, control=label):
                    self.assertEqual(
                        cm._classify_test_result(1, candidate, name, tests),
                        "inconclusive",
                    )

    def test_four_preserved_exact_logs_are_contractual_kills(self):
        for name, tests in EXACT_MUTATION_TESTS.items():
            with self.subTest(mutation=name):
                self.assertEqual(
                    cm._classify_test_result(
                        1,
                        EXACT_MUTATION_LOG_FIXTURES[name],
                        name,
                        tests,
                    ),
                    "killed",
                )

    def test_exact_log_signatures_fail_closed_on_changed_evidence(self):
        for name, tests in EXACT_MUTATION_TESTS.items():
            output = EXACT_MUTATION_LOG_FIXTURES[name]
            events = list(cm._UNITTEST_EVENT.finditer(output))
            error_event = next(event for event in events if event.group(1) == "ERROR")
            fail_event = next(event for event in events if event.group(1) == "FAIL")
            frame = re.search(
                r'(?m)^(  File "[^"\n]+", line )([0-9]+)(, in .+)$',
                output,
            )
            terminal = re.search(r"(?m)^(?:ValueError|OSError): .+$", output)
            assertion = re.search(r"(?m)^AssertionError: .+$", output)
            self.assertIsNotNone(frame)
            self.assertIsNotNone(terminal)
            self.assertIsNotNone(assertion)
            changed_frame = (
                output[:frame.start()]
                + frame.group(1)
                + str(int(frame.group(2)) + 1)
                + frame.group(3)
                + output[frame.end():]
            )
            changed_terminal = (
                output[:terminal.start()]
                + terminal.group(0) + " (changed)"
                + output[terminal.end():]
            )
            changed_assertion = (
                output[:assertion.start()]
                + assertion.group(0) + " (changed)"
                + output[assertion.end():]
            )
            changed_error_header = output.replace(
                error_event.group(0), error_event.group(0) + " (changed)", 1
            )
            changed_fail_header = output.replace(
                fail_event.group(0), fail_event.group(0) + " (changed)", 1
            )
            changed_run_count = re.sub(
                r"(?m)^Ran ([0-9]+)",
                lambda match: f"Ran {int(match.group(1)) + 1}",
                output,
                count=1,
            )
            changed_summary_count = _change_summary_count(output, "errors", -1)
            summary = cm._UNITTEST_FAILED.search(output)
            ran = cm._UNITTEST_RAN.search(output)
            self.assertIsNotNone(summary)
            self.assertIsNotNone(ran)
            incomplete_summary = output[:summary.start()]
            incomplete_run = output[:ran.start()]

            controls = (
                ("changed traceback frame", changed_frame, name, tests),
                ("changed terminal exception", changed_terminal, name, tests),
                ("changed direct assertion message", changed_assertion, name, tests),
                ("changed extraction-error header", changed_error_header, name, tests),
                ("changed direct-failure header", changed_fail_header, name, tests),
                ("divergent Ran count", changed_run_count, name, tests),
                ("divergent summary count", changed_summary_count, name, tests),
                ("missing FAILED summary", incomplete_summary, name, tests),
                ("missing Ran summary", incomplete_run, name, tests),
                ("wrong mutation name", output, name + "_other", tests),
                ("wrong test tuple", output, name, tests[:-1]),
            )
            for label, candidate, candidate_name, candidate_tests in controls:
                with self.subTest(mutation=name, control=label):
                    self.assertEqual(
                        cm._classify_test_result(
                            1, candidate, candidate_name, candidate_tests
                        ),
                        "inconclusive",
                    )

    def test_harness_errors_without_the_direct_fail_remain_inconclusive(self):
        for name, tests in EXACT_MUTATION_TESTS.items():
            output = EXACT_MUTATION_LOG_FIXTURES[name]
            failure = next(
                event for event in cm._UNITTEST_EVENT.finditer(output)
                if event.group(1) == "FAIL"
            )
            ran = cm._UNITTEST_RAN.search(output)
            summary = cm._UNITTEST_FAILED.search(output)
            error_count = cm._MUTATION_EXACT_LOG_SIGNATURES[name][2]["errors"]
            harness_only = output[:failure.start()] + output[ran.start():]
            harness_only = (
                harness_only[:summary.start()]
                + f"FAILED (errors={error_count})"
                + harness_only[summary.end():]
            )
            with self.subTest(mutation=name):
                self.assertEqual(
                    cm._classify_test_result(1, harness_only, name, tests),
                    "inconclusive",
                )

    def test_omitted_or_duplicated_extraction_events_are_inconclusive(self):
        for name, tests in EXACT_MUTATION_TESTS.items():
            output = EXACT_MUTATION_LOG_FIXTURES[name]
            events = list(cm._UNITTEST_EVENT.finditer(output))
            error_index = next(
                index for index, event in enumerate(events)
                if event.group(1) == "ERROR"
            )
            error = events[error_index]
            following = events[error_index + 1]
            omitted = output[:error.start()] + output[following.start():]
            omitted = _change_summary_count(omitted, "errors", -1)

            ran = cm._UNITTEST_RAN.search(output)
            duplicate_block = output[error.start():following.start()]
            duplicated = output[:ran.start()] + duplicate_block + output[ran.start():]
            duplicated = _change_summary_count(duplicated, "errors", 1)

            for label, candidate in (("omitted event", omitted), ("duplicated event", duplicated)):
                with self.subTest(mutation=name, control=label):
                    self.assertEqual(
                        cm._classify_test_result(1, candidate, name, tests),
                        "inconclusive",
                    )

    def test_independent_error_or_failure_added_to_exact_log_is_inconclusive(self):
        for name, tests in EXACT_MUTATION_TESTS.items():
            output = EXACT_MUTATION_LOG_FIXTURES[name]
            ran = cm._UNITTEST_RAN.search(output)
            for kind, field, terminal in (
                ("ERROR", "errors", "RuntimeError: independent"),
                ("FAIL", "failures", "AssertionError: independent"),
            ):
                event = (
                    f"{kind}: test_independent (test_unrelated.Contract.test_independent)\n"
                    f"Traceback (most recent call last):\n{terminal}\n"
                    "----------------------------------------------------------------------\n"
                )
                candidate = output[:ran.start()] + event + output[ran.start():]
                candidate = _change_summary_count(candidate, field, 1)
                with self.subTest(mutation=name, added_event=kind):
                    self.assertEqual(
                        cm._classify_test_result(1, candidate, name, tests),
                        "inconclusive",
                    )

    def test_cf_monolith_stops_reexporting_kills_only_exact_complete_log(self):
        name = "cf_monolith_stops_reexporting"
        tests = CF_MONOLITH_REEXPORT_TESTS
        catalog_entries = [
            mutation for mutation in cm.MUTATIONS if mutation.name == name
        ]
        self.assertEqual(len(catalog_entries), 1)
        self.assertEqual(catalog_entries[0].tests, tests)

        for run_id in ("fixture-a", "fixture-b"):
            output = CF_MONOLITH_REEXPORT_LOG_FIXTURE.replace(
                "__MUTATION_ROOT__",
                f"/tmp/nexus-cognitivo-mutation-{run_id}/repo0",
            )
            with self.subTest(run_id=run_id):
                self.assertNotIn("__MUTATION_ROOT__", output)
                self.assertEqual(
                    cm._classify_test_result(1, output, name, tests),
                    "killed",
                )

        output = CF_MONOLITH_REEXPORT_LOG_FIXTURE.replace(
            "__MUTATION_ROOT__",
            "/tmp/nexus-cognitivo-mutation-negative-control/repo0",
        )
        ran = cm._UNITTEST_RAN.search(output)
        summary = cm._UNITTEST_FAILED.search(output)
        events = list(cm._UNITTEST_EVENT.finditer(output))
        self.assertIsNotNone(ran)
        self.assertIsNotNone(summary)
        self.assertEqual(len(events), 4)

        extra_event = (
            "ERROR: test_unexpected (test_unrelated.Contract.test_unexpected)\n"
            "Traceback (most recent call last):\n"
            "RuntimeError: unexpected\n"
            "----------------------------------------------------------------------\n"
        )
        with_extra_event = output[: ran.start()] + extra_event + output[ran.start() :]
        with_extra_event = _change_summary_count(with_extra_event, "errors", 1)
        without_first_event = output[: events[0].start()] + output[events[1].start() :]
        without_first_event = _change_summary_count(without_first_event, "errors", -1)
        reordered_events = (
            output[: events[0].start()]
            + output[events[1].start() : events[2].start()]
            + output[events[0].start() : events[1].start()]
            + output[events[2].start() :]
        )
        truncated = (
            output
            + "\n...[TRUNCATED: 12 UTF-8 bytes omitted; SHA-256 in metadata]...\n"
        )
        event_after_summary = (
            output + "\nERROR: test_extra (test_mod.Extra.test_extra)\n"
        )
        missing_summary = output[: summary.start()]

        controls = (
            ("wrong mutation name", output, name + "_other", tests),
            ("wrong test tuple", output, name, tests[:-1]),
            (
                "altered event header",
                output.replace(
                    "test_world_model_protocol_is_used_when_available",
                    "test_world_model_protocol_changed",
                    1,
                ),
                name,
                tests,
            ),
            (
                "altered event traceback",
                output.replace(
                    "TypeError: 'NoneType' object is not callable",
                    "TypeError: altered",
                    1,
                ),
                name,
                tests,
            ),
            (
                "altered direct assertion",
                output.replace("None is not <class", "False is not <class", 1),
                name,
                tests,
            ),
            (
                "wrong test count",
                output.replace("Ran 46 tests", "Ran 45 tests", 1),
                name,
                tests,
            ),
            (
                "wrong failure summary",
                _change_summary_count(output, "errors", 1),
                name,
                tests,
            ),
            (
                "reordered failure summary",
                output.replace(
                    "FAILED (failures=1, errors=3)",
                    "FAILED (errors=3, failures=1)",
                    1,
                ),
                name,
                tests,
            ),
            ("extra event", with_extra_event, name, tests),
            ("missing event", without_first_event, name, tests),
            ("reordered events", reordered_events, name, tests),
            ("truncated transcript marker", truncated, name, tests),
            ("event after summary", event_after_summary, name, tests),
            ("missing summary", missing_summary, name, tests),
        )
        for label, candidate, candidate_name, candidate_tests in controls:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(
                        1, candidate, candidate_name, candidate_tests
                    ),
                    "inconclusive",
                )

    def test_cf_monolith_reexport_rejects_unexpected_transcript_envelope(self):
        name = "cf_monolith_stops_reexporting"
        tests = CF_MONOLITH_REEXPORT_TESTS
        output = CF_MONOLITH_REEXPORT_LOG_FIXTURE.replace(
            "__MUTATION_ROOT__",
            "/tmp/nexus-cognitivo-mutation-envelope-control/repo0",
        )
        event = cm._UNITTEST_EVENT.search(output)
        events = list(cm._UNITTEST_EVENT.finditer(output))
        summary = cm._UNITTEST_FAILED.search(output)
        self.assertIsNotNone(event)
        self.assertGreaterEqual(len(events), 2)
        self.assertIsNotNone(summary)

        changed_path = output.replace(
            "/tmp/nexus-cognitivo-mutation-envelope-control/repo0",
            "/tmp/nexus-cognitivo-mutation-envelope-other/repo17",
        )
        changed_tmp_root = output.replace(
            "/tmp/nexus-cognitivo-mutation-envelope-control/repo0",
            "/var/tmp/nexus-cognitivo-mutation-envelope-control/repo0",
        )
        changed_duration = re.sub(
            r"(?m)^Ran 46 tests in [0-9]+\.[0-9]{3}s$",
            "Ran 46 tests in 12.345s",
            output,
            count=1,
        )
        self.assertEqual(
            cm._classify_test_result(1, changed_path, name, tests), "killed"
        )
        self.assertEqual(
            cm._classify_test_result(1, changed_tmp_root, name, tests), "killed"
        )
        self.assertEqual(
            cm._classify_test_result(1, changed_duration, name, tests), "killed"
        )

        with_extra_before_events = (
            output[: event.start()]
            + "unexpected runner preamble __MUTATION_ROOT__/not-a-capture\n"
            + output[event.start() :]
        )
        with_extra_between_events = (
            output[: events[1].start()]
            + "unexpected runner interstitial\n"
            + output[events[1].start() :]
        )
        with_extra_after_summary = (
            output[: summary.end()]
            + "\nunexpected runner trailer\n"
            + output[summary.end() :]
        )
        for label, candidate in (
            ("extra before events", with_extra_before_events),
            ("extra between events", with_extra_between_events),
            ("extra after summary", with_extra_after_summary),
        ):
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, name, tests),
                    "inconclusive",
                )

    def test_cf_monolith_reexport_accepts_only_exact_optional_dependency_banners(self):
        name = "cf_monolith_stops_reexporting"
        tests = CF_MONOLITH_REEXPORT_TESTS
        known_transcript = CF_MONOLITH_REEXPORT_LOG_FIXTURE.replace(
            "__MUTATION_ROOT__",
            "/tmp/nexus-cognitivo-mutation-dependency-control/repo0",
        )
        psutil_unavailable = "⚠️  psutil not available - install for system monitoring"
        semantic_available = "✅ FAISS + SentenceTransformers loaded successfully"
        semantic_unavailable = (
            "⚠️  FAISS/SentenceTransformers not available - using keyword fallback"
        )
        optional_banners = {
            psutil_unavailable,
            semantic_available,
            semantic_unavailable,
        }
        output = "".join(
            line
            for line in known_transcript.splitlines(keepends=True)
            if (line[:-1] if line.endswith("\n") else line) not in optional_banners
        )
        post_log_start = output.index("🔮💭 POST 37 - RealCounterfactualReasoningEngine initialized")
        first_event_start = cm._UNITTEST_EVENT.search(output).start()

        def with_banner_before_events(banner):
            return output[:first_event_start] + f"{banner}\n" + output[first_event_start:]

        def with_banner_after_all_logs(banner):
            return output.rstrip("\n") + f"\n{banner}\n"

        def with_banners(banners):
            return (
                output[:post_log_start]
                + "".join(f"{banner}\n" for banner in banners)
                + output[post_log_start:]
            )

        self.assertEqual(
            cm._classify_test_result(1, output, name, tests),
            "killed",
        )

        for psutil_installed in (True, False):
            for semantic_dependencies_installed in (True, False):
                banners = []
                if not psutil_installed:
                    banners.append(psutil_unavailable)
                banners.append(
                    semantic_available
                    if semantic_dependencies_installed
                    else semantic_unavailable
                )
                candidate = with_banners(banners)
                with self.subTest(
                    psutil_installed=psutil_installed,
                    semantic_dependencies_installed=semantic_dependencies_installed,
                ):
                    self.assertEqual(
                        cm._classify_test_result(1, candidate, name, tests),
                        "killed",
                    )

        invalid_transcripts = (
            (
                "duplicate psutil banner",
                with_banners(
                    [psutil_unavailable, psutil_unavailable, semantic_unavailable]
                ),
            ),
            (
                "duplicate semantic banner",
                with_banners(
                    [psutil_unavailable, semantic_unavailable, semantic_unavailable]
                ),
            ),
            (
                "both semantic alternatives",
                with_banners(
                    [psutil_unavailable, semantic_unavailable, semantic_available]
                ),
            ),
            (
                "altered banner",
                with_banners(
                    [
                        "⚠️ psutil not available - install for system monitoring",
                        semantic_unavailable,
                    ]
                ),
            ),
            (
                "arbitrary banner",
                with_banners(["⚠️  optional dependency warning", semantic_unavailable]),
            ),
            ("psutil banner before first event", with_banner_before_events(psutil_unavailable)),
            (
                "semantic banner before first event",
                with_banner_before_events(semantic_unavailable),
            ),
            ("psutil banner after all logs", with_banner_after_all_logs(psutil_unavailable)),
            (
                "semantic banner after all logs",
                with_banner_after_all_logs(semantic_unavailable),
            ),
        )
        for label, candidate in invalid_transcripts:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, name, tests),
                    "inconclusive",
                )

    def test_cf_monolith_stops_reexporting_is_inconclusive_when_saved_transcript_truncates(
        self,
    ):
        mutation = next(
            mutation
            for mutation in cm.MUTATIONS
            if mutation.name == "cf_monolith_stops_reexporting"
        )
        target = self.root / mutation.target
        target.parent.mkdir(parents=True)
        target.write_text(mutation.needle, encoding="utf-8")
        output = CF_MONOLITH_REEXPORT_LOG_FIXTURE.replace(
            "__MUTATION_ROOT__",
            "/tmp/nexus-cognitivo-mutation-truncated-record/repo0",
        )

        with (
            mock.patch.object(cm, "run_tests", return_value=(1, output)) as run,
            mock.patch.object(cm, "OUTPUT_TRANSCRIPT_MAX_BYTES", 1024),
        ):
            result = cm.evaluate_mutation(self.root, mutation)

        run.assert_called_once()
        self.assertTrue(result["output_transcript"]["truncated"])
        self.assertFalse(result["output_transcript"]["complete"])
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(target.read_text(encoding="utf-8"), mutation.needle)


if __name__ == "__main__":
    unittest.main()
