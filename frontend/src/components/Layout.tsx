import React, { useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { ArrowRight, Menu, X } from "lucide-react";

const NAV_ITEMS = [
  { to: "/", label: "Home" },
  { to: "/scanner", label: "Scanner" },
  { to: "/analytics", label: "Analytics" },
  { to: "/performance", label: "Performance" },
  { to: "/history", label: "History" },
  { to: "/about", label: "About" },
];

const ShieldBrandIcon: React.FC = () => (
  <svg viewBox="0 0 28 28" className="w-7 h-7 shrink-0" aria-hidden="true">
    <path
      d="M14 2.5L24 6.5V13.4C24 19.3 19.7 24.4 14 26C8.3 24.4 4 19.3 4 13.4V6.5L14 2.5Z"
      fill="#EFF6FF"
      stroke="#2563EB"
      strokeWidth="2"
    />
    <path
      d="M9.8 14.1L12.7 17L18.4 11.2"
      fill="none"
      stroke="#0D9488"
      strokeWidth="2.2"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-[#0F172A]">
        <header className="sticky top-0 z-30 bg-white/95 border-b border-[#E2E8F0]">
          <div className="max-w-[1200px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
            <NavLink
              to="/"
              className="flex items-center gap-2.5 text-[#0F172A] font-display font-bold text-lg tracking-tight"
            >
              <ShieldBrandIcon />
              <span>JobShield AI</span>
            </NavLink>

            <nav className="hidden md:flex items-center gap-1" aria-label="Primary">
              {NAV_ITEMS.map((item) => {
                const isActive =
                  item.to === "/"
                    ? location.pathname === "/"
                    : location.pathname.startsWith(item.to);
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    className={`relative px-3.5 py-2 text-sm font-medium rounded-[10px] transition-colors ${
                      isActive ? "text-[#2563EB]" : "text-[#475569] hover:text-[#0F172A]"
                    }`}
                  >
                    {isActive && (
                      <motion.span
                        layoutId="activeNavPill"
                        transition={{ type: "spring", stiffness: 460, damping: 34 }}
                        className="absolute inset-0 bg-[#EFF6FF] rounded-[10px] -z-10"
                      />
                    )}
                    {item.label}
                  </NavLink>
                );
              })}
            </nav>

            <div className="flex items-center gap-2">
              <NavLink
                to="/scanner"
                className="hidden sm:inline-flex items-center gap-1.5 px-3.5 py-2 bg-[#2563EB] hover:bg-[#1D4ED8] text-white text-xs font-semibold rounded-[10px] shadow-sm transition-colors"
              >
                <span>Scan Posting</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </NavLink>

              <button
                type="button"
                className="md:hidden p-2 rounded-[10px] border border-[#E2E8F0] text-[#475569] hover:text-[#0F172A]"
                onClick={() => setMobileOpen((prev) => !prev)}
                aria-label="Toggle navigation menu"
              >
                {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
              </button>
            </div>
          </div>

          <AnimatePresence>
            {mobileOpen && (
              <motion.nav
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={{ duration: 0.18 }}
                className="md:hidden overflow-hidden border-t border-[#E2E8F0] bg-white px-4 py-2 space-y-1"
              >
                {NAV_ITEMS.map((item) => (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.to === "/"}
                    onClick={() => setMobileOpen(false)}
                    className={({ isActive }) =>
                      `block px-3 py-2 text-sm font-medium rounded-[10px] ${
                        isActive
                          ? "bg-[#EFF6FF] text-[#2563EB]"
                          : "text-[#475569] hover:bg-[#F1F5F9]"
                      }`
                    }
                  >
                    {item.label}
                  </NavLink>
                ))}
              </motion.nav>
            )}
          </AnimatePresence>
        </header>

        <main className="flex-1 w-full">{children}</main>

        <footer className="border-t border-[#E2E8F0] bg-white py-6 mt-12">
          <div className="max-w-[1200px] mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-xs text-[#475569]">
            <div className="flex items-center gap-2">
              <ShieldBrandIcon />
              <span className="font-medium text-[#0F172A]">JobShield AI</span>
              <span>· Explainable Fake Job Posting Detection</span>
            </div>
            <span>Calibrated ML risk estimates for screening support; always verify employers independently.</span>
          </div>
        </footer>
      </div>
    </MotionConfig>
  );
};
