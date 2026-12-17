import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { AlertCircle, Loader2, RotateCcw, Search, Sparkles } from "lucide-react";
import { api } from "../api/client";
import { PageFade } from "../components/MotionPrimitives";
import type { PredictRequestPayload, ScanMode } from "../types/api";

const MAX_FULL_TEXT = 30000;

const QUICK_SAMPLES = {
  suspicious: {
    title: "Remote Data Entry Specialist - Immediate Start",
    full_text:
      "Remote Data Entry Clerk - Immediate Start!\n\n" +
      "Earn $550 daily working from home with flexible hours and no prior experience required. " +
      "Weekly direct payouts guaranteed. Candidates must apply immediately via WhatsApp or email " +
      "hiring.fastdesk@gmail.com. A refundable $45 registration fee is required for training kit setup.",
  },
  legitimate: {
    title: "Backend Software Engineer (Python / PostgreSQL)",
    full_text:
      "Acme Cloud Systems is hiring a Backend Software Engineer in New York (Hybrid).\n\n" +
      "Responsibilities: Design, build, and maintain reliable REST APIs and background data pipelines " +
      "using Python, FastAPI, PostgreSQL, and Docker. Collaborate with product and SRE teams on code " +
      "reviews, automated integration tests, and observability dashboards.\n\n" +
      "Requirements: 3+ years of production Python development, relational database modeling, and Git CI/CD.\n" +
      "Benefits: Competitive base salary, comprehensive medical and dental coverage, 401(k) matching, and paid time off.",
  },
};

const DETAILED_SAMPLES = {
  suspicious: {
    title: "Administrative Assistant Work From Home",
    company_profile: "",
    description:
      "Urgent hiring for part-time Administrative Assistant. Earn $400 per day typing simple forms from home. " +
      "No interview needed. Send your full name, bank account details, and contact hrdesk@yahoo.com for immediate onboarding.",
    requirements: "Basic internet connection. No experience needed.",
    benefits: "Guaranteed daily cash payouts and equipment bonus.",
    location: "US, , ",
    department: "",
    salary_range: "90000-140000",
    employment_type: "Part-time",
    required_experience: "Entry level",
    required_education: "High School or equivalent",
    industry: "Administrative",
    function: "Administrative",
    telecommuting: 1,
    has_company_logo: 0,
    has_questions: 0,
  },
  legitimate: {
    title: "Senior Data Analyst",
    company_profile:
      "Northstar Logistics provides supply-chain analytics and fleet optimization software to enterprise distributors across North America.",
    description:
      "We are seeking a Senior Data Analyst to partner with operations and finance stakeholders. " +
      "You will develop SQL data models, validate forecasting metrics, build executive reporting views, " +
      "and document schema standards across our analytics warehouse.",
    requirements:
      "Bachelor's degree in Statistics, Computer Science, or related field; 4+ years SQL and Python experience.",
    benefits:
      "Medical, dental, vision insurance, 401(k) match, annual learning stipend, and 20 days PTO.",
    location: "US, IL, Chicago",
    department: "Analytics",
    salary_range: "105000-125000",
    employment_type: "Full-time",
    required_experience: "Mid-Senior level",
    required_education: "Bachelor's Degree",
    industry: "Logistics and Supply Chain",
    function: "Data Analyst",
    telecommuting: 0,
    has_company_logo: 1,
    has_questions: 1,
  },
};

const inputCls =
  "w-full px-3.5 py-2.5 text-sm border border-[#CBD5E1] rounded-[10px] bg-white text-[#0F172A] placeholder:text-[#94A3B8] transition-all focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20 focus:border-[#2563EB]";

export const ScannerPage: React.FC = () => {
  const navigate = useNavigate();
  const reduced = useReducedMotion();
  const [scanMode, setScanMode] = useState<ScanMode>("quick");
  const [saveHistory, setSaveHistory] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [quickTitle, setQuickTitle] = useState("");
  const [fullText, setFullText] = useState("");

  const [title, setTitle] = useState("");
  const [companyProfile, setCompanyProfile] = useState("");
  const [description, setDescription] = useState("");
  const [requirements, setRequirements] = useState("");
  const [benefits, setBenefits] = useState("");
  const [location, setLocation] = useState("");
  const [department, setDepartment] = useState("");
  const [salaryRange, setSalaryRange] = useState("");
  const [employmentType, setEmploymentType] = useState("");
  const [requiredExperience, setRequiredExperience] = useState("");
  const [requiredEducation, setRequiredEducation] = useState("");
  const [industry, setIndustry] = useState("");
  const [jobFunction, setJobFunction] = useState("");
  const [telecommuting, setTelecommuting] = useState(0);
  const [hasCompanyLogo, setHasCompanyLogo] = useState(0);
  const [hasQuestions, setHasQuestions] = useState(0);

  const handleClear = () => {
    setError(null);
    if (scanMode === "quick") {
      setQuickTitle("");
      setFullText("");
    } else {
      setTitle("");
      setCompanyProfile("");
      setDescription("");
      setRequirements("");
      setBenefits("");
      setLocation("");
      setDepartment("");
      setSalaryRange("");
      setEmploymentType("");
      setRequiredExperience("");
      setRequiredEducation("");
      setIndustry("");
      setJobFunction("");
      setTelecommuting(0);
      setHasCompanyLogo(0);
      setHasQuestions(0);
    }
  };

  const loadSample = (kind: "suspicious" | "legitimate") => {
    setError(null);
    if (scanMode === "quick") {
      setQuickTitle(QUICK_SAMPLES[kind].title);
      setFullText(QUICK_SAMPLES[kind].full_text);
    } else {
      const s = DETAILED_SAMPLES[kind];
      setTitle(s.title);
      setCompanyProfile(s.company_profile);
      setDescription(s.description);
      setRequirements(s.requirements);
      setBenefits(s.benefits);
      setLocation(s.location);
      setDepartment(s.department);
      setSalaryRange(s.salary_range);
      setEmploymentType(s.employment_type);
      setRequiredExperience(s.required_experience);
      setRequiredEducation(s.required_education);
      setIndustry(s.industry);
      setJobFunction(s.function);
      setTelecommuting(s.telecommuting);
      setHasCompanyLogo(s.has_company_logo);
      setHasQuestions(s.has_questions);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (scanMode === "quick") {
      if (fullText.trim().length < 20) {
        setError("Please paste a job circular with at least 20 characters.");
        return;
      }
    } else {
      if (title.trim().length < 2) {
        setError("Please enter a valid job title (at least 2 characters).");
        return;
      }
      if (description.trim().length < 20) {
        setError("Please enter a job description with at least 20 characters.");
        return;
      }
    }

    const payload: PredictRequestPayload =
      scanMode === "quick"
        ? {
            scan_mode: "quick",
            save_history: saveHistory,
            title: quickTitle.trim() || undefined,
            full_text: fullText,
          }
        : {
            scan_mode: "detailed",
            save_history: saveHistory,
            title,
            company_profile: companyProfile,
            description,
            requirements,
            benefits,
            location,
            department,
            salary_range: salaryRange,
            employment_type: employmentType,
            required_experience: requiredExperience,
            required_education: requiredEducation,
            industry,
            function: jobFunction,
            telecommuting,
            has_company_logo: hasCompanyLogo,
            has_questions: hasQuestions,
          };

    setLoading(true);
    try {
      const result = await api.predict(payload);
      if (result.history_id !== null) {
        navigate(`/results/${result.history_id}`, { state: { result } });
      } else {
        navigate("/results", { state: { result } });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction request failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <PageFade className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8 space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="space-y-1">
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-[#0F172A] tracking-tight">
            Job Posting Scanner
          </h1>
          <p className="text-sm text-[#475569]">
            Choose Quick Scan for pasted circulars or Detailed Scan when structured metadata is available.
          </p>
        </div>

        {/* Modern Segmented Tabs */}
        <div
          className="inline-flex p-1 bg-[#EFF6FF] border border-[#DBEAFE] rounded-[12px] self-start"
          role="tablist"
          aria-label="Scan mode"
        >
          {(
            [
              { id: "quick", label: "Quick Scan" },
              { id: "detailed", label: "Detailed Scan" },
            ] as const
          ).map((tab) => {
            const active = scanMode === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => {
                  setScanMode(tab.id);
                  setError(null);
                }}
                className={`relative px-4 py-2 text-sm font-semibold rounded-[10px] transition-colors z-10 ${
                  active ? "text-[#0F172A]" : "text-[#475569] hover:text-[#0F172A]"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="scannerTab"
                    transition={{ type: "spring", stiffness: 460, damping: 34 }}
                    className="absolute inset-0 bg-white rounded-[10px] shadow-sm -z-10"
                  />
                )}
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="bg-white border border-[#E2E8F0] rounded-[14px] shadow-sm overflow-hidden">
        {/* Refined Sample Controls Bar */}
        <div className="px-5 sm:px-6 py-3.5 bg-[#F8FAFC] border-b border-[#E2E8F0] flex flex-wrap items-center justify-between gap-3">
          <span className="text-xs font-medium text-[#475569] flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-[#0D9488]" />
            <span>Try a sample posting (runs live model inference):</span>
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => loadSample("legitimate")}
              className="px-3 py-1.5 text-xs font-medium bg-white border border-[#CBD5E1] rounded-[10px] text-[#0F172A] hover:border-[#0D9488] hover:text-[#0D9488] transition-colors"
            >
              Load Legitimate Sample
            </button>
            <button
              type="button"
              onClick={() => loadSample("suspicious")}
              className="px-3 py-1.5 text-xs font-medium bg-white border border-[#CBD5E1] rounded-[10px] text-[#0F172A] hover:border-[#DC2626] hover:text-[#DC2626] transition-colors"
            >
              Load Suspicious Sample
            </button>
          </div>
        </div>

        {/* Live scanning progress indicator during real API request */}
        <AnimatePresence>
          {loading && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              className="bg-[#EFF6FF] border-b border-[#DBEAFE] px-6 py-3 space-y-2"
            >
              <div className="flex items-center justify-between text-xs font-medium text-[#1D4ED8]">
                <span>Running calibrated NLP model and phrase attribution...</span>
                <Loader2 className="w-4 h-4 animate-spin" />
              </div>
              <div className="h-1.5 bg-[#DBEAFE] rounded-full overflow-hidden">
                <motion.div
                  className="h-full w-1/3 bg-[#2563EB] rounded-full"
                  animate={reduced ? undefined : { x: ["-100%", "300%"] }}
                  transition={{ duration: 1.1, repeat: Infinity, ease: "easeInOut" }}
                />
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        <form onSubmit={handleSubmit} className="p-5 sm:p-7 space-y-6">
          {scanMode === "quick" ? (
            <div className="space-y-5">
              <div>
                <label
                  htmlFor="quick-title"
                  className="block text-sm font-medium text-[#0F172A] mb-1.5"
                >
                  Job Title <span className="text-xs font-normal text-[#475569]">(Optional)</span>
                </label>
                <input
                  id="quick-title"
                  type="text"
                  maxLength={300}
                  value={quickTitle}
                  onChange={(e) => setQuickTitle(e.target.value)}
                  placeholder="e.g. Backend Software Engineer"
                  className={inputCls}
                />
              </div>

              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label
                    htmlFor="quick-full-text"
                    className="block text-sm font-medium text-[#0F172A]"
                  >
                    Job Circular Text <span className="text-[#DC2626]">*</span>
                  </label>
                  <span className="text-xs text-[#475569] font-mono">
                    {fullText.length.toLocaleString()} / {MAX_FULL_TEXT.toLocaleString()}
                  </span>
                </div>
                <textarea
                  id="quick-full-text"
                  rows={10}
                  maxLength={MAX_FULL_TEXT}
                  value={fullText}
                  onChange={(e) => setFullText(e.target.value)}
                  placeholder="Paste the complete job posting, responsibilities, compensation, and application instructions..."
                  className={`${inputCls} leading-relaxed`}
                />
              </div>
            </div>
          ) : (
            <div className="space-y-6">
              <div className="space-y-4">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-[#0D9488]">
                  Role &amp; Description
                </h2>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <label
                      htmlFor="detailed-title"
                      className="block text-sm font-medium text-[#0F172A] mb-1.5"
                    >
                      Job Title <span className="text-[#DC2626]">*</span>
                    </label>
                    <input
                      id="detailed-title"
                      type="text"
                      maxLength={300}
                      value={title}
                      onChange={(e) => setTitle(e.target.value)}
                      placeholder="e.g. Senior Data Analyst"
                      className={inputCls}
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="detailed-location"
                      className="block text-sm font-medium text-[#0F172A] mb-1.5"
                    >
                      Location
                    </label>
                    <input
                      id="detailed-location"
                      type="text"
                      maxLength={300}
                      value={location}
                      onChange={(e) => setLocation(e.target.value)}
                      placeholder="e.g. US, NY, New York"
                      className={inputCls}
                    />
                  </div>
                </div>

                <div>
                  <div className="flex items-center justify-between mb-1.5">
                    <label
                      htmlFor="detailed-description"
                      className="block text-sm font-medium text-[#0F172A]"
                    >
                      Job Description <span className="text-[#DC2626]">*</span>
                    </label>
                    <span className="text-xs text-[#475569] font-mono">
                      {description.length.toLocaleString()} / 15,000
                    </span>
                  </div>
                  <textarea
                    id="detailed-description"
                    rows={5}
                    maxLength={15000}
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    placeholder="Core responsibilities, team structure, and work schedule..."
                    className={inputCls}
                  />
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <label
                      htmlFor="detailed-company"
                      className="block text-sm font-medium text-[#0F172A] mb-1.5"
                    >
                      Company Profile
                    </label>
                    <textarea
                      id="detailed-company"
                      rows={3}
                      maxLength={15000}
                      value={companyProfile}
                      onChange={(e) => setCompanyProfile(e.target.value)}
                      placeholder="Company overview and domain..."
                      className={inputCls}
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="detailed-requirements"
                      className="block text-sm font-medium text-[#0F172A] mb-1.5"
                    >
                      Requirements
                    </label>
                    <textarea
                      id="detailed-requirements"
                      rows={3}
                      maxLength={15000}
                      value={requirements}
                      onChange={(e) => setRequirements(e.target.value)}
                      placeholder="Skills, tools, and credentials..."
                      className={inputCls}
                    />
                  </div>
                </div>
              </div>

              <div className="space-y-4 pt-4 border-t border-[#E2E8F0]">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-[#0D9488]">
                  Compensation &amp; Metadata
                </h2>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div>
                    <label
                      htmlFor="detailed-benefits"
                      className="block text-sm font-medium text-[#0F172A] mb-1.5"
                    >
                      Benefits
                    </label>
                    <input
                      id="detailed-benefits"
                      type="text"
                      maxLength={15000}
                      value={benefits}
                      onChange={(e) => setBenefits(e.target.value)}
                      placeholder="Health, 401k, PTO..."
                      className={inputCls}
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="detailed-salary"
                      className="block text-sm font-medium text-[#0F172A] mb-1.5"
                    >
                      Salary Range
                    </label>
                    <input
                      id="detailed-salary"
                      type="text"
                      maxLength={300}
                      value={salaryRange}
                      onChange={(e) => setSalaryRange(e.target.value)}
                      placeholder="e.g. 90000-120000"
                      className={inputCls}
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="detailed-department"
                      className="block text-sm font-medium text-[#0F172A] mb-1.5"
                    >
                      Department
                    </label>
                    <input
                      id="detailed-department"
                      type="text"
                      maxLength={300}
                      value={department}
                      onChange={(e) => setDepartment(e.target.value)}
                      placeholder="e.g. Engineering"
                      className={inputCls}
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
                  <div>
                    <label
                      htmlFor="detailed-emp-type"
                      className="block text-xs font-medium text-[#0F172A] mb-1"
                    >
                      Employment Type
                    </label>
                    <select
                      id="detailed-emp-type"
                      value={employmentType}
                      onChange={(e) => setEmploymentType(e.target.value)}
                      className={inputCls}
                    >
                      <option value="">Unspecified</option>
                      <option value="Full-time">Full-time</option>
                      <option value="Part-time">Part-time</option>
                      <option value="Contract">Contract</option>
                      <option value="Temporary">Temporary</option>
                      <option value="Other">Other</option>
                    </select>
                  </div>
                  <div>
                    <label
                      htmlFor="detailed-exp"
                      className="block text-xs font-medium text-[#0F172A] mb-1"
                    >
                      Experience Level
                    </label>
                    <select
                      id="detailed-exp"
                      value={requiredExperience}
                      onChange={(e) => setRequiredExperience(e.target.value)}
                      className={inputCls}
                    >
                      <option value="">Unspecified</option>
                      <option value="Internship">Internship</option>
                      <option value="Entry level">Entry level</option>
                      <option value="Associate">Associate</option>
                      <option value="Mid-Senior level">Mid-Senior level</option>
                      <option value="Director">Director</option>
                      <option value="Executive">Executive</option>
                      <option value="Not Applicable">Not Applicable</option>
                    </select>
                  </div>
                  <div>
                    <label
                      htmlFor="detailed-edu"
                      className="block text-xs font-medium text-[#0F172A] mb-1"
                    >
                      Education
                    </label>
                    <select
                      id="detailed-edu"
                      value={requiredEducation}
                      onChange={(e) => setRequiredEducation(e.target.value)}
                      className={inputCls}
                    >
                      <option value="">Unspecified</option>
                      <option value="High School or equivalent">High School or equivalent</option>
                      <option value="Associate Degree">Associate Degree</option>
                      <option value="Bachelor's Degree">Bachelor&apos;s Degree</option>
                      <option value="Master's Degree">Master&apos;s Degree</option>
                      <option value="Certification">Certification</option>
                      <option value="Professional">Professional</option>
                    </select>
                  </div>
                  <div>
                    <label
                      htmlFor="detailed-industry"
                      className="block text-xs font-medium text-[#0F172A] mb-1"
                    >
                      Industry
                    </label>
                    <input
                      id="detailed-industry"
                      type="text"
                      maxLength={160}
                      value={industry}
                      onChange={(e) => setIndustry(e.target.value)}
                      placeholder="e.g. Computer Software"
                      className={inputCls}
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="detailed-function"
                      className="block text-xs font-medium text-[#0F172A] mb-1"
                    >
                      Function
                    </label>
                    <input
                      id="detailed-function"
                      type="text"
                      maxLength={160}
                      value={jobFunction}
                      onChange={(e) => setJobFunction(e.target.value)}
                      placeholder="e.g. Engineering"
                      className={inputCls}
                    />
                  </div>
                </div>

                <div className="flex flex-wrap gap-6 pt-1">
                  <label className="inline-flex items-center gap-2 text-sm text-[#0F172A]">
                    <input
                      type="checkbox"
                      checked={telecommuting === 1}
                      onChange={(e) => setTelecommuting(e.target.checked ? 1 : 0)}
                      className="rounded border-[#CBD5E1] text-[#2563EB]"
                    />
                    <span>Remote / Telecommuting</span>
                  </label>
                  <label className="inline-flex items-center gap-2 text-sm text-[#0F172A]">
                    <input
                      type="checkbox"
                      checked={hasCompanyLogo === 1}
                      onChange={(e) => setHasCompanyLogo(e.target.checked ? 1 : 0)}
                      className="rounded border-[#CBD5E1] text-[#2563EB]"
                    />
                    <span>Verified Company Logo Present</span>
                  </label>
                  <label className="inline-flex items-center gap-2 text-sm text-[#0F172A]">
                    <input
                      type="checkbox"
                      checked={hasQuestions === 1}
                      onChange={(e) => setHasQuestions(e.target.checked ? 1 : 0)}
                      className="rounded border-[#CBD5E1] text-[#2563EB]"
                    />
                    <span>Has Screening Questions</span>
                  </label>
                </div>
              </div>
            </div>
          )}

          {error && (
            <div className="flex items-start gap-2 bg-[#FEF2F2] border border-[#FECACA] text-[#DC2626] rounded-[10px] px-3.5 py-2.5 text-sm">
              <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div className="pt-4 border-t border-[#E2E8F0] flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <label className="inline-flex items-center gap-2 text-sm text-[#475569]">
              <input
                type="checkbox"
                checked={saveHistory}
                onChange={(e) => setSaveHistory(e.target.checked)}
                className="rounded border-[#CBD5E1] text-[#2563EB]"
              />
              <span>Save this scan to local prediction history</span>
            </label>

            <div className="flex items-center gap-3">
              <motion.button
                whileTap={{ scale: 0.98 }}
                type="button"
                onClick={handleClear}
                disabled={loading}
                className="inline-flex items-center gap-1.5 px-4 py-2.5 text-sm font-medium border border-[#CBD5E1] rounded-[10px] text-[#475569] hover:text-[#0F172A] hover:bg-[#F8FAFC] disabled:opacity-50 transition-colors"
              >
                <RotateCcw className="w-4 h-4" />
                <span>Clear</span>
              </motion.button>

              <motion.button
                whileHover={{ y: -1 }}
                whileTap={{ scale: 0.98 }}
                type="submit"
                disabled={loading}
                className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold bg-[#2563EB] hover:bg-[#1D4ED8] text-white rounded-[10px] shadow-sm disabled:opacity-60 transition-colors"
              >
                {loading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Scanning...</span>
                  </>
                ) : (
                  <>
                    <Search className="w-4 h-4" />
                    <span>Analyze Job Posting</span>
                  </>
                )}
              </motion.button>
            </div>
          </div>
        </form>
      </div>
    </PageFade>
  );
};
