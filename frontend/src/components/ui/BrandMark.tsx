import React from "react";

/** Vertex Lattice brand mark. Mirrors public/icons/openmesh-mark.svg. */
export const BrandMark: React.FC<{ size?: number; className?: string }> = ({ size = 20, className = "brand-mark" }) => (
  <svg width={size} height={size} viewBox="0 0 1024 1024" fill="none" className={className} aria-hidden="true">
    <rect width="1024" height="1024" rx="180" fill="#101112" />
    <path d="M212.0 248.0 L764.0 196.0 L452.0 544.0 Z" fill="#2C4C44" />
    <path d="M764.0 196.0 L814.0 756.0 L452.0 544.0 Z" fill="#73C7B2" />
    <path d="M173.4 253.4 L253.4 821.4 A39.0 39.0 0 0 0 330.6 810.6 L250.6 242.6 A39.0 39.0 0 0 0 173.4 253.4 Z" fill="#73C7B2" />
    <path d="M296.5 854.7 L818.5 794.7 A39.0 39.0 0 0 0 809.5 717.3 L287.5 777.3 A39.0 39.0 0 0 0 296.5 854.7 Z" fill="#73C7B2" />
    <path d="M215.1 280.9 L767.1 228.9 A33.0 33.0 0 0 0 760.9 163.1 L208.9 215.1 A33.0 33.0 0 0 0 215.1 280.9 Z" fill="#73C7B2" />
    <path d="M320.4 832.7 L480.4 560.7 A33.0 33.0 0 0 0 423.6 527.3 L263.6 799.3 A33.0 33.0 0 0 0 320.4 832.7 Z" fill="#ADCFC6" />
    <path d="M737.2 172.0 L425.2 520.0 A36.0 36.0 0 0 0 478.8 568.0 L790.8 220.0 A36.0 36.0 0 0 0 737.2 172.0 Z" fill="#ADCFC6" />
    <circle cx="212" cy="248" r="66" fill="#101112" />
    <circle cx="212" cy="248" r="44" fill="#E8E9E6" />
    <circle cx="764" cy="196" r="74" fill="#101112" />
    <circle cx="764" cy="196" r="50" fill="#E8E9E6" />
    <circle cx="452" cy="544" r="80" fill="#101112" />
    <circle cx="452" cy="544" r="54" fill="#E8E9E6" />
    <circle cx="292" cy="816" r="66" fill="#101112" />
    <circle cx="292" cy="816" r="44" fill="#E8E9E6" />
    <circle cx="814" cy="756" r="70" fill="#101112" />
    <circle cx="814" cy="756" r="48" fill="#E8E9E6" />
  </svg>
);

