"use client";
import { useEffect } from "react";
import { useRouter } from "next/navigation";

/** 공개하지 않는 페이지(lib/features.ts)에 주소로 들어오면 홈으로 보낸다. 화면에는 아무것도 그리지 않는다 */
export default function HiddenRedirect() {
  const router = useRouter();
  useEffect(() => {
    router.replace("/");
  }, [router]);
  return null;
}
