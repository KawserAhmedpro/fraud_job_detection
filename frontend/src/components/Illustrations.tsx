import React from "react";
import { motion, useReducedMotion } from "framer-motion";

export const JobScanIllustration: React.FC = () => {
  const reduced = useReducedMotion();

  return (
    <div className="relative bg-[#EFF6FF] border border-[#DBEAFE] rounded-[14px] p-5 sm:p-6 shadow-sm">
      <svg
        viewBox="0 0 460 330"
        className="w-full h-auto block"
        role="img"
        aria-label="Animated job circular scanning illustration"
      >
        {/* Document card */}
        <rect
          x="32"
          y="24"
          width="336"
          height="282"
          rx="12"
          fill="#FFFFFF"
          stroke="#CBD5E1"
          strokeWidth="1.5"
        />

        {/* Document top header */}
        <rect x="54" y="46" width="128" height="14" rx="4" fill="#0F172A" />
        <rect x="54" y="68" width="90" height="9" rx="3" fill="#94A3B8" />
        <rect x="278" y="46" width="68" height="22" rx="6" fill="#EFF6FF" stroke="#BFDBFE" />
        <text
          x="312"
          y="61"
          textAnchor="middle"
          fontSize="10"
          fontWeight="600"
          fill="#2563EB"
          fontFamily="Inter, sans-serif"
        >
          SCANNING
        </text>
        <line x1="54" y1="90" x2="346" y2="90" stroke="#E2E8F0" strokeWidth="1" />

        {/* Body text lines */}
        <rect x="54" y="108" width="272" height="10" rx="3" fill="#E2E8F0" />
        <rect x="54" y="128" width="220" height="10" rx="3" fill="#E2E8F0" />

        {/* Highlighted phrase 1 (flagged risk phrase) */}
        <motion.rect
          x="54"
          y="150"
          width="148"
          height="16"
          rx="4"
          fill="#FEE2E2"
          stroke="#FCA5A5"
          strokeWidth="1"
          animate={reduced ? undefined : { opacity: [0.35, 1, 1, 0.35] }}
          transition={{ duration: 4.2, repeat: Infinity, times: [0, 0.25, 0.75, 1] }}
        />
        <rect x="62" y="155" width="132" height="6" rx="2" fill="#DC2626" opacity="0.75" />
        <rect x="210" y="153" width="126" height="10" rx="3" fill="#E2E8F0" />

        <rect x="54" y="178" width="284" height="10" rx="3" fill="#E2E8F0" />

        {/* Highlighted phrase 2 (legitimate signal) */}
        <rect x="54" y="198" width="110" height="10" rx="3" fill="#E2E8F0" />
        <motion.rect
          x="172"
          y="195"
          width="136"
          height="16"
          rx="4"
          fill="#CCFBF1"
          stroke="#5EEAD4"
          strokeWidth="1"
          animate={reduced ? undefined : { opacity: [0.35, 0.35, 1, 0.35] }}
          transition={{ duration: 4.2, repeat: Infinity, times: [0, 0.3, 0.65, 1] }}
        />
        <rect x="180" y="200" width="120" height="6" rx="2" fill="#0D9488" opacity="0.85" />

        <rect x="54" y="226" width="250" height="10" rx="3" fill="#E2E8F0" />
        <rect x="54" y="246" width="190" height="10" rx="3" fill="#E2E8F0" />

        {/* Footer confidence bar */}
        <rect x="54" y="272" width="292" height="14" rx="5" fill="#F8FAFC" stroke="#E2E8F0" />
        <motion.rect
          x="56"
          y="274"
          width="180"
          height="10"
          rx="4"
          fill="#0D9488"
          animate={reduced ? undefined : { width: [90, 210, 175, 90] }}
          transition={{ duration: 4.2, repeat: Infinity, ease: "easeInOut" }}
        />

        {/* Smooth moving royal blue scanning beam */}
        <motion.g
          animate={reduced ? undefined : { y: [0, 165, 0] }}
          transition={{ duration: 4.2, repeat: Infinity, ease: "easeInOut" }}
        >
          <rect x="34" y="96" width="332" height="14" fill="#2563EB" opacity="0.1" />
          <line x1="34" y1="103" x2="366" y2="103" stroke="#2563EB" strokeWidth="2" />
        </motion.g>

        {/* Shield Verification Badge */}
        <motion.g
          transform="translate(328, 178)"
          animate={reduced ? undefined : { scale: [1, 1.04, 1] }}
          transition={{ duration: 3.2, repeat: Infinity, ease: "easeInOut" }}
        >
          <rect
            x="0"
            y="0"
            width="104"
            height="112"
            rx="12"
            fill="#FFFFFF"
            stroke="#CBD5E1"
            strokeWidth="1.5"
          />
          <path
            d="M52 20L76 30V48C76 64.5 65.8 78.6 52 84C38.2 78.6 28 64.5 28 48V30L52 20Z"
            fill="#EFF6FF"
            stroke="#2563EB"
            strokeWidth="2"
          />
          <motion.path
            d="M42 51L49 58L63 43"
            fill="none"
            stroke="#0D9488"
            strokeWidth="3"
            strokeLinecap="round"
            strokeLinejoin="round"
            animate={reduced ? undefined : { opacity: [0.65, 1, 0.65] }}
            transition={{ duration: 2.8, repeat: Infinity, ease: "easeInOut" }}
          />
          <text
            x="52"
            y="100"
            textAnchor="middle"
            fontSize="10"
            fontWeight="600"
            fill="#0F172A"
            fontFamily="Inter, sans-serif"
          >
            Explainable AI
          </text>
        </motion.g>
      </svg>
    </div>
  );
};

export const EmptyAnalyticsIllustration: React.FC = () => (
  <svg
    viewBox="0 0 220 140"
    className="w-44 h-28 mx-auto"
    role="img"
    aria-label="No scan history available"
  >
    <rect x="28" y="20" width="144" height="98" rx="10" fill="#FFFFFF" stroke="#CBD5E1" strokeWidth="1.5" />
    <rect x="48" y="76" width="18" height="26" rx="3" fill="#DBEAFE" />
    <rect x="76" y="60" width="18" height="42" rx="3" fill="#BFDBFE" />
    <rect x="104" y="48" width="18" height="54" rx="3" fill="#99F6E4" />
    <rect x="132" y="68" width="18" height="34" rx="3" fill="#DBEAFE" />
    <circle cx="164" cy="92" r="22" fill="#EFF6FF" stroke="#2563EB" strokeWidth="2" />
    <line x1="179" y1="107" x2="195" y2="123" stroke="#2563EB" strokeWidth="3" strokeLinecap="round" />
    <path d="M156 92L162 98L173 86" fill="none" stroke="#0D9488" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);
