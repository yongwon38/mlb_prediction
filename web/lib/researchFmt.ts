// /research 숫자 표기 (ko · en 공용). 야구식 소수 (.389), 음수는 유니코드 마이너스
import type { CI } from "./research";

const minus = (s: string) => s.replace(/^-/, "−");
/** 소수 셋째 자리, 앞 0 생략 : 0.389 -> .389, -0.154 -> −.154 */
export const r3 = (v: number) => minus(v.toFixed(3).replace(/^(-?)0\./, "$1."));
/** 소수 둘째 자리, 앞 0 생략 */
export const r2 = (v: number) => minus(v.toFixed(2).replace(/^(-?)0\./, "$1."));
/** 부호 붙인 값 : +22.9, −2.8. 표시 자릿수에서 0 이면 부호 없이 0.0 */
export const sg = (v: number, d = 1) => {
  const s = Math.abs(v).toFixed(d);
  return Number(s) === 0 ? s : `${v >= 0 ? "+" : "−"}${s}`;
};
/** 눈금 숫자 : +5, 0, −5 */
export const tick = (v: number) => (v > 0 ? `+${v}` : v < 0 ? `−${-v}` : "0");
/** 비율 -> 백분율 숫자 (기호 없음) : 0.341 -> 34.1 */
export const p1 = (v: number) => (v * 100).toFixed(1);
/** 비율 -> 정수 백분율 : 0.582 -> 58 */
export const p0 = (v: number) => (v * 100).toFixed(0);
/** 95% 구간 [하한, 상한] 을 표기 함수로 */
export const ci = (c: CI, f: (v: number) => string = r3, sep = " to ") => `${f(c[1])}${sep}${f(c[2])}`;
/** 부호 붙인 소수 셋째 자리 : +.021 */
export const s3 = (v: number) => `${v >= 0 ? "+" : "−"}${r3(Math.abs(v))}`;
