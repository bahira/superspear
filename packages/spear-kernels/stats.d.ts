/** Statistical and risk helpers built on the SPEAR kernels. */
export interface PortfolioPosition {
  mu: number;
  sigma: number;
  size: number;
}
export interface PortfolioRisk {
  alpha: number;
  var: number;
  cvar: number;
}
export declare const pdf: (x: number) => number;
export declare const cdf: (x: number) => number;
export declare const probit: (p: number) => number;
export declare const qfunc: (x: number) => number;
export declare const berBpsk: (snrDb: number) => number;
export declare const berQam: (m: number, snrDb: number) => number;
export declare const varNormal: (mu: number, sigma: number, alpha?: number) => number;
export declare function portfolioVar(positions: PortfolioPosition[], scenarios?: number[]): PortfolioRisk[];
export declare const pValue: (z: number) => number;
export declare function bonferroni(zScores: number[], familyAlpha?: number): Array<{ z: number; p: number; significant: boolean }>;
export declare const conversionProb: (score: number) => number;
declare const stats: {
  pdf: typeof pdf; cdf: typeof cdf; probit: typeof probit; qfunc: typeof qfunc;
  berBpsk: typeof berBpsk; berQam: typeof berQam; varNormal: typeof varNormal;
  portfolioVar: typeof portfolioVar; pValue: typeof pValue; bonferroni: typeof bonferroni;
  conversionProb: typeof conversionProb;
};
export default stats;
