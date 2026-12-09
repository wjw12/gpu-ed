# Background and references

Every entry was checked against Crossref (`api.crossref.org/works/<DOI>`)
and, where an arXiv number is given, against the arXiv record, unless it is marked otherwise.
Entries marked *preprint* have no confirmed journal version.

## Background

**Exact diagonalisation as an impurity solver.** Dynamical mean-field theory (DMFT) maps a
lattice model onto a quantum impurity coupled to a bath [1]. Caffarel and Krauth [2] introduced
the exact-diagonalisation (ED) solver: the bath is replaced by a small number of discrete
levels and the resulting finite Hamiltonian is solved by Lanczos. ED works at zero temperature,
has no sign problem and gives real-frequency spectra directly, but the Hilbert space grows
exponentially with the number of bath levels. Lu and Haverkort review the method [3].

**Cluster DMFT and d-wave superconductivity on the 2×2 plaquette.** Cluster extensions of DMFT
[4–6] replace the single impurity site by a cluster; the 2×2 plaquette is the smallest cluster
that hosts d-wave pairing. ED studies of the superconducting plaquette include Kancharla et
al. [7], Capone and Kotliar [8], Civelli et al. [9–11], Kyung et al. [12], Sakai et al.
[13, 14], Foley et al. [15] and later work from the same groups [16–18]. All of those we checked
use a bath of 8 orbitals (12 orbitals in total), and several say that this is a resource
limit: "Nb = 8, which is the limit in practice accessible with standard computational
resources" [10]; "Time and memory constraints limit the number of bath orbitals to 8" [15].
PyQCM [19, 20] is the open implementation of this line of work.

**Bath size and discretisation.** How a finite bath is parametrised, and how many levels are
needed, is a known source of systematic error. Koch, Sangiovanni and Gunnarsson [21] analysed
sum rules and bath symmetries for cluster methods and concluded that a reliable 2×2
parametrisation needs so many bath sites "that Lanczos calculations are hardly feasible with
current computers". Sénéchal [22] studied the choice of distance function in the bath fit;
Liebsch and Tong [23] and Liebsch and Ishida [24] discuss bath size and temperature in
finite-temperature ED (12 to 15 levels in total). The recent sub-bath construction [25] reaches
4-site clusters with 16 bath orbitals by splitting the bath into independently solved parts,
which is an additional approximation and not one exact diagonalisation.

**Larger baths by truncation.** Several solvers reach many more bath orbitals by restricting the
Hilbert space: truncated configuration interaction [26], variational and adaptively truncated
bases [27, 28], natural-orbital bases [3, 29–32], adaptive-sampling CI [34] and the
natural-orbitals renormalisation group [33, 35–37]. Matrix-product-state solvers use DMRG and
its variants [38–42]. These methods are controlled approximations whose accuracy depends on a
truncation parameter and, for tensor networks, on entanglement. gpu-ed is complementary: it
keeps the full sector, so results are exact for the given bath and can serve as a reference for
truncated solvers at 12 to 14 bath orbitals.

**Open ED codes.** EDIpack [43, 44] is a parallel (MPI) Lanczos solver for single-site
multi-orbital impurities; its superconducting mode is s-wave with orbital-diagonal bath pairing,
and cluster DMFT is listed as an outlook (GPL-3.0). PyQCM [20] covers quantum cluster methods
including superconducting CDMFT with a CPU ED solver (GPL-3.0). HΦ [45] is a general
lattice-model ED package, Quanty [46, 47] a many-body script language used for impurity and
spectroscopy problems, Pomerol [48] a finite-temperature ED code (MPL-2.0), and TRIQS [49] a
toolbox with several impurity solvers. GPU Lanczos has been demonstrated for Hubbard clusters
[50–52]. We did not find a published GPU ED impurity solver for DMFT or cluster DMFT; that is
the result of a limited search, not a claim of absence.

## Bath sizes in the literature

- Found: every exact-ED study of the superconducting 2×2 plaquette that we checked (2005–2021:
  refs. 7–18) uses 8 bath orbitals. Lu and Sénéchal [17] quote a Hilbert space of 2^24 for a
  case without particle-number or spin conservation, again 12 orbitals.
- Not found: any published superconducting 2×2 CDMFT with an untruncated ED solver and more
  than 8 bath orbitals. The search was a set of web and arXiv queries plus full-text checks of
  the papers listed; theses and papers that state the bath size only in the body could have
  been missed.
- Normal state: a 2026 preprint with a cluster extension of EDIpack [53] states that for the
  plaquette "the restriction goes as tight as two or three copies of the cluster", i.e. 8 or 12
  bath sites with particle number and spin conserved. Which size was used was not confirmed.
  Koch et al. [21] used 12 bath sites, but for a two-site cluster in one dimension.
- General ED sizes: EDIpack reports scaling benchmarks at 12, 15 and 18 total levels in the
  normal state [43]; Liebsch and Ishida 12 to 15 levels at finite temperature [24]; HΦ about
  20 sites for itinerant electrons on large clusters [45]. These are larger total orbital
  counts than the 16 to 18 orbitals here, on CPU clusters and with particle number conserved.

## References

1. A. Georges, G. Kotliar, W. Krauth, M. J. Rozenberg, "Dynamical mean-field theory of strongly correlated fermion systems and the limit of infinite dimensions", Rev. Mod. Phys. **68**, 13 (1996). doi:10.1103/RevModPhys.68.13
2. M. Caffarel, W. Krauth, "Exact diagonalization approach to correlated fermions in infinite dimensions: Mott transition and superconductivity", Phys. Rev. Lett. **72**, 1545 (1994). doi:10.1103/PhysRevLett.72.1545
3. Y. Lu, M. W. Haverkort, "Exact diagonalization as an impurity solver in dynamical mean field theory", Eur. Phys. J. Spec. Top. **226**, 2549 (2017). doi:10.1140/epjst/e2017-70042-4
4. A. I. Lichtenstein, M. I. Katsnelson, "Antiferromagnetism and d-wave superconductivity in cuprates: A cluster dynamical mean-field theory", Phys. Rev. B **62**, R9283 (2000). doi:10.1103/PhysRevB.62.R9283
5. G. Kotliar, S. Y. Savrasov, G. Pálsson, G. Biroli, "Cellular dynamical mean field approach to strongly correlated systems", Phys. Rev. Lett. **87**, 186401 (2001). doi:10.1103/PhysRevLett.87.186401
6. T. Maier, M. Jarrell, T. Pruschke, M. H. Hettler, "Quantum cluster theories", Rev. Mod. Phys. **77**, 1027 (2005). doi:10.1103/RevModPhys.77.1027
7. S. S. Kancharla, B. Kyung, D. Sénéchal, M. Civelli, M. Capone, G. Kotliar, A.-M. S. Tremblay, "Anomalous superconductivity and its competition with antiferromagnetism in doped Mott insulators", Phys. Rev. B **77**, 184516 (2008). doi:10.1103/PhysRevB.77.184516
8. M. Capone, G. Kotliar, "Competition between d-wave superconductivity and antiferromagnetism in the two-dimensional Hubbard model", Phys. Rev. B **74**, 054513 (2006). doi:10.1103/PhysRevB.74.054513
9. M. Civelli, M. Capone, A. Georges, K. Haule, O. Parcollet, T. D. Stanescu, G. Kotliar, "Nodal-antinodal dichotomy and the two gaps of a superconducting doped Mott insulator", Phys. Rev. Lett. **100**, 046402 (2008). doi:10.1103/PhysRevLett.100.046402
10. M. Civelli, "Doping-driven evolution of the superconducting state from a doped Mott insulator: Cluster dynamical mean-field theory", Phys. Rev. B **79**, 195113 (2009). doi:10.1103/PhysRevB.79.195113
11. M. Civelli, M. Capone, S. S. Kancharla, O. Parcollet, G. Kotliar, "Dynamical breakup of the Fermi surface in a doped Mott insulator", Phys. Rev. Lett. **95**, 106402 (2005). doi:10.1103/PhysRevLett.95.106402 (normal state)
12. B. Kyung, D. Sénéchal, A.-M. S. Tremblay, "Pairing dynamics in strongly correlated superconductivity", Phys. Rev. B **80**, 205109 (2009). doi:10.1103/PhysRevB.80.205109
13. S. Sakai, M. Civelli, M. Imada, "Hidden fermionic excitation boosting high-temperature superconductivity in cuprates", Phys. Rev. Lett. **116**, 057003 (2016). doi:10.1103/PhysRevLett.116.057003
14. S. Sakai, M. Civelli, M. Imada, "Hidden-fermion representation of self-energy in pseudogap and superconducting states of the two-dimensional Hubbard model", Phys. Rev. B **94**, 115130 (2016). doi:10.1103/PhysRevB.94.115130
15. A. Foley, S. Verret, A.-M. S. Tremblay, D. Sénéchal, "Coexistence of superconductivity and antiferromagnetism in the Hubbard model for cuprates", Phys. Rev. B **99**, 184510 (2019). doi:10.1103/PhysRevB.99.184510
16. S. Verret, J. Roy, A. Foley, M. Charlebois, D. Sénéchal, A.-M. S. Tremblay, "Intrinsic cluster-shaped density waves in cellular dynamical mean-field theory", Phys. Rev. B **100**, 224520 (2019). doi:10.1103/PhysRevB.100.224520
17. X. Lu, D. Sénéchal, "Parity-mixing superconducting phase in the Rashba-Hubbard model and its topological properties from dynamical mean-field theory", Phys. Rev. B **98**, 245118 (2018). doi:10.1103/PhysRevB.98.245118
18. S. S. Dash, D. Sénéchal, "Pseudogap transition within the superconducting phase in the three-band Hubbard model", Phys. Rev. B **100**, 214509 (2019). doi:10.1103/PhysRevB.100.214509; N. Kowalski, S. S. Dash, P. Sémon, D. Sénéchal, A.-M. S. Tremblay, "Oxygen hole content, charge-transfer gap, covalency, and cuprate superconductivity", Proc. Natl. Acad. Sci. USA **118**, e2106476118 (2021). doi:10.1073/pnas.2106476118
19. D. Sénéchal, "An introduction to quantum cluster methods", arXiv:0806.2690 (preprint; no journal version on the arXiv record).
20. T. N. Dionne, A. Foley, M. Rousseau, D. Sénéchal, "Pyqcm: An open-source Python library for quantum cluster methods", SciPost Phys. Codebases **23** (2023). doi:10.21468/SciPostPhysCodeb.23. Code: https://github.com/pyqcm-project/pyqcm (GPL-3.0).
21. E. Koch, G. Sangiovanni, O. Gunnarsson, "Sum rules and bath parametrization for quantum cluster theories", Phys. Rev. B **78**, 115102 (2008). doi:10.1103/PhysRevB.78.115102
22. D. Sénéchal, "Bath optimization in the cellular dynamical mean-field theory", Phys. Rev. B **81**, 235125 (2010). doi:10.1103/PhysRevB.81.235125
23. A. Liebsch, N.-H. Tong, "Finite-temperature exact diagonalization cluster dynamical mean-field study of the two-dimensional Hubbard model: Pseudogap, non-Fermi-liquid behavior, and particle-hole asymmetry", Phys. Rev. B **80**, 165126 (2009). doi:10.1103/PhysRevB.80.165126
24. A. Liebsch, H. Ishida, "Temperature and bath size in exact diagonalization dynamical mean field theory", J. Phys.: Condens. Matter **24**, 053201 (2012). doi:10.1088/0953-8984/24/5/053201
25. A. de Lagrave, D. Sénéchal, M. Charlebois, "Subbath cluster dynamical mean-field theory", Phys. Rev. B **113**, 165127 (2026). doi:10.1103/g5gl-sfk4
26. D. Zgid, E. Gull, G. K.-L. Chan, "Truncated configuration interaction expansions as solvers for correlated quantum impurity models and dynamical mean-field theory", Phys. Rev. B **86**, 165128 (2012). doi:10.1103/PhysRevB.86.165128
27. C. Lin, A. A. Demkov, "Efficient variational approach to the impurity problem and its application to the dynamical mean-field theory", Phys. Rev. B **88**, 035123 (2013). doi:10.1103/PhysRevB.88.035123
28. A. Go, A. J. Millis, "Adaptively truncated Hilbert space based impurity solver for dynamical mean-field theory", Phys. Rev. B **96**, 085139 (2017). doi:10.1103/PhysRevB.96.085139
29. Y. Lu, M. Höppner, O. Gunnarsson, M. W. Haverkort, "Efficient real-frequency solver for dynamical mean-field theory", Phys. Rev. B **90**, 085102 (2014). doi:10.1103/PhysRevB.90.085102
30. Y. Lu, X. Cao, P. Hansmann, M. W. Haverkort, "Natural-orbital impurity solver and projection approach for Green's functions", Phys. Rev. B **100**, 115134 (2019). doi:10.1103/PhysRevB.100.115134
31. S. Bi, L. Huang, N.-H. Tong, "Natural orbital-based Lanczos method for Anderson impurity models", Comput. Phys. Commun. **235**, 196 (2019). doi:10.1016/j.cpc.2018.09.002
32. M. Kitatani, S. Sakai, R. Arita, "Natural orbital impurity solver for real-frequency properties at finite temperature", Phys. Rev. B **108**, 195124 (2023). doi:10.1103/PhysRevB.108.195124
33. J.-M. Wang, Y.-H. Tian, Y. Chen, R. Zheng, R.-Q. He, Z.-Y. Lu, "iNORG: An open-source quantum impurity solver package based on the natural orbitals renormalization group", arXiv:2607.13993 (*preprint*).
34. C. Mejuto-Zaera, N. M. Tubman, K. B. Whaley, "Dynamical mean field theory simulations with the adaptive sampling configuration interaction method", Phys. Rev. B **100**, 125165 (2019). doi:10.1103/PhysRevB.100.125165
35. R.-Q. He, Z.-Y. Lu, "Quantum renormalization groups based on natural orbitals", Phys. Rev. B **89**, 085108 (2014). doi:10.1103/PhysRevB.89.085108
36. J.-M. Wang, J.-X. Wang, R.-Q. He, L. Huang, Z.-Y. Lu, "Ab initio dynamical mean field theory with natural orbitals renormalization group impurity solver", npj Comput. Mater. **11**, 86 (2025). doi:10.1038/s41524-025-01586-6
37. J.-M. Wang, Y. Chen, Y.-H. Tian, R.-Q. He, Z.-Y. Lu, "Solving multiorbital dynamical mean-field theory using natural orbitals renormalization group", arXiv:2209.14178 (*preprint; journal version not confirmed*).
38. D. J. García, K. Hallberg, M. J. Rozenberg, "Dynamical mean field theory with the density matrix renormalization group", Phys. Rev. Lett. **93**, 246403 (2004). doi:10.1103/PhysRevLett.93.246403
39. F. A. Wolf, I. P. McCulloch, O. Parcollet, U. Schollwöck, "Chebyshev matrix product state impurity solver for dynamical mean-field theory", Phys. Rev. B **90**, 115124 (2014). doi:10.1103/PhysRevB.90.115124
40. M. Ganahl, M. Aichhorn, H. G. Evertz, P. Thunström, K. Held, F. Verstraete, "Efficient DMFT impurity solver using real-time dynamics with matrix product states", Phys. Rev. B **92**, 155132 (2015). doi:10.1103/PhysRevB.92.155132
41. F. A. Wolf, A. Go, I. P. McCulloch, A. J. Millis, U. Schollwöck, "Imaginary-time matrix product state impurity solver for dynamical mean-field theory", Phys. Rev. X **5**, 041032 (2015). doi:10.1103/PhysRevX.5.041032
42. D. Bauernfeind, M. Zingl, R. Triebl, M. Aichhorn, H. G. Evertz, "Fork tensor-product states: Efficient multiorbital real-time DMFT solver", Phys. Rev. X **7**, 031013 (2017). doi:10.1103/PhysRevX.7.031013
43. A. Amaricci, L. Crippa, A. Scazzola, F. Petocchi, G. Mazza, L. de Medici, M. Capone, "EDIpack: A parallel exact diagonalization package for quantum impurity problems", Comput. Phys. Commun. **273**, 108261 (2022). doi:10.1016/j.cpc.2021.108261
44. L. Crippa, I. Krivenko, S. Giuli, G. Bellomia, A. Kowalski, F. Petocchi, et al. (13 authors), "Next-generation EDIpack: A Lanczos-based package for quantum impurity models featuring general broken-symmetry phases, flexible bath topologies and multi-platform interoperability", SciPost Phys. Codebases **58** (2025). doi:10.21468/SciPostPhysCodeb.58
45. M. Kawamura, K. Yoshimi, T. Misawa, Y. Yamaji, S. Todo, N. Kawashima, "Quantum lattice model solver HΦ", Comput. Phys. Commun. **217**, 180 (2017). doi:10.1016/j.cpc.2017.04.006
46. M. W. Haverkort, M. Zwierzycki, O. K. Andersen, "Multiplet ligand-field theory using Wannier orbitals", Phys. Rev. B **85**, 165113 (2012). doi:10.1103/PhysRevB.85.165113
47. M. W. Haverkort, "Quanty for core level spectroscopy - excitons, resonances and band excitations in time and frequency domain", J. Phys.: Conf. Ser. **712**, 012001 (2016). doi:10.1088/1742-6596/712/1/012001
48. A. E. Antipov, I. Krivenko, "pomerol: 1.1", Zenodo (2015). doi:10.5281/zenodo.17900. Code: https://github.com/pomerol-ed/pomerol (MPL-2.0).
49. O. Parcollet, M. Ferrero, T. Ayral, H. Hafermann, I. Krivenko, L. Messio, P. Seth, "TRIQS: A toolbox for research on interacting quantum systems", Comput. Phys. Commun. **196**, 398 (2015). doi:10.1016/j.cpc.2015.04.023
50. T. Siro, A. Harju, "Exact diagonalization of the Hubbard model on graphics processing units", Comput. Phys. Commun. **183**, 1884 (2012). doi:10.1016/j.cpc.2012.04.006
51. T. Siro, A. Harju, "Exact diagonalization of quantum lattice models on coprocessors", Comput. Phys. Commun. **207**, 274 (2016). doi:10.1016/j.cpc.2016.07.018
52. S. Yamada, T. Imamura, M. Machida, "High performance eigenvalue solver in exact-diagonalization method for Hubbard model on CUDA GPU", in Advances in Parallel Computing (IOS Press, 2016). doi:10.3233/978-1-61499-621-7-361 (*volume and pages not confirmed*)
53. G. Bellomia, C. Mejuto-Zaera, M. Capone, A. Amaricci, "Symmetry-resolved quasilocal entanglement as a key to Mott and pseudogap physics in plaquette CDMFT", arXiv:2610.34470 (*preprint*).

## Verification notes

- Titles are the published ones; several arXiv versions carry different titles (refs. 1, 2, 10, 13, 23, 42).
- The arXiv records of refs. 1 and 2 carry no DOI; they were matched to the journal papers by authors and topic.
- Quotes on bath size come from the arXiv full texts of the cited papers, not the journal PDFs.
- EDIpack's scope ("single-site, multi-orbital", s-wave superconducting mode, GPL-3.0) is from its 2025 paper and repository README; a d-wave plaquette mode was not found there, which is not proof that none exists.
- Not verified and therefore not cited: parallel-Lanczos results for Hubbard clusters of about 24 sites (Dolfen, Koch); an arXiv number for refs. 3 and 47.
