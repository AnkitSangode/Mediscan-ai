
import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowLeft,
  ArrowUpRight,
  BrainCircuit,
  ClipboardCheck,
  Clock3,
  Database,
  FileImage,
  Plus,
  RefreshCw,
  Search,
  X,
} from "lucide-react";

import AIAnalysis from "./AIAnalysis";
import Reviews from "./Reviews";

import Sidebar from "../components/layout/Sidebar";
import StatCard from "../components/dashboard/StatCard";

import { studyService } from "../services/api";
import type { Study } from "../types/study";

export default function Dashboard() {
  const [studies, setStudies] = useState<Study[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");

  const [orthancId, setOrthancId] = useState("");
  const [importing, setImporting] = useState(false);

  const [message, setMessage] = useState("");
  const [activePage, setActivePage] = useState("Dashboard");
  const [showImport, setShowImport] = useState(false);

  const [selectedStudy, setSelectedStudy] = useState<Study | null>(null);

  // Fetch studies from the backend.
  const loadStudies = useCallback(async () => {
    try {
      setLoading(true);
      setError("");

      const data = await studyService.getStudies();
      setStudies(data);

      setSelectedStudy((current) => {
        if (!current) return null;
        return data.find((study) => study.id === current.id) ?? null;
      });
    } catch {
      setError(
        "Unable to load studies. Check that the FastAPI backend is running."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStudies();
  }, [loadStudies]);

  // Import an existing study from Orthanc.
  const handleImport = async (event: React.FormEvent) => {
    event.preventDefault();

    if (!orthancId.trim()) return;

    try {
      setImporting(true);
      setMessage("");

      await studyService.importStudy(orthancId.trim());

      setOrthancId("");
      setShowImport(false);
      setMessage("Study imported successfully.");

      await loadStudies();
    } catch (error: any) {
      const detail = error.response?.data?.detail;

      setMessage(
        typeof detail === "string"
          ? detail
          : "Unable to import study. Check the Orthanc Study ID."
      );
    } finally {
      setImporting(false);
    }
  };

  // Search studies by MediScan ID, Orthanc ID, or modality.
  const filteredStudies = studies.filter((study) => {
    const query = search.toLowerCase();

    return (
      study.id.toLowerCase().includes(query) ||
      (study.orthanc_study_id || "").toLowerCase().includes(query) ||
      study.modality.toLowerCase().includes(query)
    );
  });

  // Dashboard statistics.
  const processedCount = studies.filter(
    (study) => study.status === "COMPLETED"
  ).length;

  const pendingCount = studies.filter(
    (study) => study.status === "UPLOADED"
  ).length;

  // Sidebar navigation.
  const handleNavigation = (page: string) => {
    setActivePage(page);
    setMessage("");

    if (page !== "Studies") {
      setSelectedStudy(null);
    }
  };

  // Open a study in Study Explorer.
  const handleSelectStudy = (study: Study) => {
    setSelectedStudy(study);
    setActivePage("Studies");
    setMessage("");
  };

  const formatDate = (value: string | null) => {
    if (!value) return "Not available";

    const date = new Date(value);

    if (Number.isNaN(date.getTime())) return value;

    return date.toLocaleString();
  };

  // Reusable study table.
  const renderStudiesTable = (limit?: number) => {
    const visibleStudies =
      typeof limit === "number"
        ? filteredStudies.slice(0, limit)
        : filteredStudies;

    if (loading) {
      return (
        <div className="table-state">
          <RefreshCw className="spin" size={22} />
          <p>Loading studies...</p>
        </div>
      );
    }

    if (error) {
      return (
        <div className="table-state error-state">
          <p>{error}</p>

          <button
            className="secondary-button"
            onClick={() => void loadStudies()}
          >
            Try again
          </button>
        </div>
      );
    }

    if (visibleStudies.length === 0) {
      return (
        <div className="table-state">
          <Database size={28} />
          <h3>No studies found</h3>
          <p>Import a study from Orthanc to get started.</p>

          <button
            className="secondary-button"
            onClick={() => setShowImport(true)}
          >
            <Plus size={16} />
            Import your first study
          </button>
        </div>
      );
    }

    return (
      <div className="table-wrapper">
        <table>
          <thead>
            <tr>
              <th>Study ID</th>
              <th>Orthanc ID</th>
              <th>Modality</th>
              <th>Study date</th>
              <th>Status</th>
              <th>Created</th>
            </tr>
          </thead>

          <tbody>
            {visibleStudies.map((study) => (
              <tr key={study.id}>
                <td>
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => handleSelectStudy(study)}
                    title="Open study details"
                  >
                    <div className="study-id">
                      <div className="study-file-icon">
                        <FileImage size={17} />
                      </div>

                      <span>{study.id.slice(0, 13)}...</span>
                      <ArrowUpRight size={14} />
                    </div>
                  </button>
                </td>

                <td className="muted-cell">
                  {study.orthanc_study_id
                    ? `${study.orthanc_study_id.slice(0, 13)}...`
                    : "—"}
                </td>

                <td>
                  <span className="modality-tag">
                    {study.modality}
                  </span>
                </td>

                <td>{study.study_date || "—"}</td>

                <td>
                  <span
                    className={`status-tag ${study.status.toLowerCase()}`}
                  >
                    {study.status}
                  </span>
                </td>

                <td className="muted-cell">
                  {new Date(study.created_at).toLocaleDateString()}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  };

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onNavigate={handleNavigation}
      />

      <main className="main-content">
        {/* Top navigation bar */}
        <header className="topbar">
          <div>
            <div className="breadcrumb">
              Workspace <span>/</span> {activePage}
              {selectedStudy && activePage === "Studies" && (
                <>
                  <span>/</span> Study Details
                </>
              )}
            </div>

            <h1>
              {selectedStudy && activePage === "Studies"
                ? "Study Details"
                : activePage}
            </h1>

            <p>
              Medical imaging research and analysis workspace
            </p>
          </div>

          <div className="topbar-actions">
            <div className="environment-label">
              <span className="status-dot" />
              Research environment
            </div>

            <button
              className="icon-button"
              onClick={() => void loadStudies()}
              title="Refresh studies"
            >
              <RefreshCw size={18} />
            </button>

            <button
              className="primary-button"
              onClick={() => {
                setMessage("");
                setShowImport(true);
              }}
            >
              <Plus size={18} />
              Import study
            </button>
          </div>
        </header>

        <section className="content-area">
          {/* Notification banner */}
          {message && (
            <div className="message-banner">
              <span>{message}</span>

              <button onClick={() => setMessage("")}>
                <X size={16} />
              </button>
            </div>
          )}

          {/* AI Analysis workspace */}
          {activePage === "AI Analysis" && <AIAnalysis />}

          {/* Reviews workspace */}
          {activePage === "Reviews" && <Reviews />}

          {/* Settings placeholder */}
          {activePage === "Settings" && (
            <div className="placeholder-panel">
              <Activity size={32} />
              <h2>Settings</h2>
              <p>
                This workspace will be connected in a future milestone.
              </p>
            </div>
          )}

          {/* Study Explorer */}
          {activePage === "Studies" && (
            <>
              {selectedStudy ? (
                <>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: "16px",
                      marginBottom: "20px",
                      flexWrap: "wrap",
                    }}
                  >
                    <button
                      className="secondary-button"
                      onClick={() => setSelectedStudy(null)}
                    >
                      <ArrowLeft size={16} />
                      Back to all studies
                    </button>

                    <span className="result-count">
                      Study Explorer
                    </span>
                  </div>

                  {/* Study information */}
                  <section
                    className="panel"
                    style={{ padding: "24px" }}
                  >
                    <div className="panel-heading">
                      <div>
                        <h2>Study information</h2>
                        <p>
                          Detailed information for the selected imaging
                          study.
                        </p>
                      </div>

                      <span
                        className={`status-tag ${selectedStudy.status.toLowerCase()}`}
                      >
                        {selectedStudy.status}
                      </span>
                    </div>

                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns:
                          "repeat(auto-fit, minmax(220px, 1fr))",
                        gap: "20px",
                        marginTop: "24px",
                      }}
                    >
                      <div>
                        <p className="muted-cell">
                          MediScan Study ID
                        </p>
                        <strong style={{ overflowWrap: "anywhere" }}>
                          {selectedStudy.id}
                        </strong>
                      </div>

                      <div>
                        <p className="muted-cell">
                          Orthanc Study ID
                        </p>
                        <strong style={{ overflowWrap: "anywhere" }}>
                          {selectedStudy.orthanc_study_id || "Not linked"}
                        </strong>
                      </div>

                      <div>
                        <p className="muted-cell">Modality</p>
                        <span className="modality-tag">
                          {selectedStudy.modality}
                        </span>
                      </div>

                      <div>
                        <p className="muted-cell">Study date</p>
                        <strong>
                          {selectedStudy.study_date || "Not available"}
                        </strong>
                      </div>

                      <div>
                        <p className="muted-cell">Current status</p>
                        <strong>{selectedStudy.status}</strong>
                      </div>

                      <div>
                        <p className="muted-cell">
                          Imported into MediScan
                        </p>
                        <strong>
                          {formatDate(selectedStudy.created_at)}
                        </strong>
                      </div>
                    </div>
                  </section>

                  {/* Study actions */}
                  <section
                    className="panel"
                    style={{
                      padding: "24px",
                      marginTop: "20px",
                    }}
                  >
                    <div className="panel-heading">
                      <div>
                        <h2>Explore this study</h2>
                        <p>
                          Continue with an existing MediScan AI workflow.
                        </p>
                      </div>
                    </div>

                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns:
                          "repeat(auto-fit, minmax(220px, 1fr))",
                        gap: "16px",
                        marginTop: "20px",
                      }}
                    >
                      <button
                        className="secondary-button"
                        style={{
                          justifyContent: "flex-start",
                          padding: "18px",
                          minHeight: "76px",
                        }}
                        onClick={() => {
                          setSelectedStudy(null);
                          setActivePage("AI Analysis");
                        }}
                      >
                        <BrainCircuit size={21} />

                        <span>
                          <strong>AI Analysis</strong>
                          <br />
                          <small>Run or inspect segmentation</small>
                        </span>

                        <ArrowUpRight size={17} />
                      </button>

                      <button
                        className="secondary-button"
                        style={{
                          justifyContent: "flex-start",
                          padding: "18px",
                          minHeight: "76px",
                        }}
                        onClick={() => {
                          setSelectedStudy(null);
                          setActivePage("Reviews");
                        }}
                      >
                        <ClipboardCheck size={21} />

                        <span>
                          <strong>Review History</strong>
                          <br />
                          <small>
                            Inspect decisions and audit logs
                          </small>
                        </span>

                        <ArrowUpRight size={17} />
                      </button>
                    </div>

                    {/* Fixed information strip for dark theme */}
                    <div
                      style={{
                        display: "flex",
                        gap: "10px",
                        alignItems: "flex-start",
                        marginTop: "22px",
                        padding: "14px",
                        borderRadius: "8px",
                        background: "rgba(96, 165, 250, 0.08)",
                        border: "1px solid rgba(96, 165, 250, 0.20)",
                        color: "#cbd5e1",
                      }}
                    >
                      <Activity
                        size={18}
                        style={{
                          flexShrink: 0,
                          color: "#60a5fa",
                        }}
                      />

                      <p
                        style={{
                          margin: 0,
                          fontSize: "13px",
                          lineHeight: 1.6,
                          color: "#cbd5e1",
                        }}
                      >
                        These actions open the existing workspaces. Select
                        this study again in the AI Analysis or Reviews page
                        to continue working with it.
                      </p>
                    </div>
                  </section>
                </>
              ) : (
                <>
                  <div className="welcome-row">
                    <div>
                      <h2>Study Explorer</h2>
                      <p>
                        Browse your imported studies and select one to
                        explore its details.
                      </p>
                    </div>

                    <span className="date-label">
                      <Database size={15} />
                      {studies.length} total studies
                    </span>
                  </div>
                </>
              )}

              {/* All studies table */}
              {!selectedStudy && (
                <section className="panel studies-panel">
                  <div className="panel-heading">
                    <div>
                      <h2>All studies</h2>
                      <p>
                        Select a study ID to open its details.
                      </p>
                    </div>
                  </div>

                  <div className="table-toolbar">
                    <div className="search-box">
                      <Search size={17} />

                      <input
                        value={search}
                        onChange={(event) =>
                          setSearch(event.target.value)
                        }
                        placeholder="Search by study ID or modality..."
                      />
                    </div>

                    <span className="result-count">
                      {filteredStudies.length} studies
                    </span>
                  </div>

                  {renderStudiesTable()}
                </section>
              )}
            </>
          )}

          {/* Dashboard workspace */}
          {activePage === "Dashboard" && (
            <>
              <div className="welcome-row">
                <div>
                  <h2>Overview</h2>
                  <p>
                    Monitor imaging studies and AI analysis activity.
                  </p>
                </div>

                <span className="date-label">
                  <Clock3 size={15} />
                  Live study data
                </span>
              </div>

              {/* Statistics */}
              <div className="stats-grid">
                <StatCard
                  title="Total studies"
                  value={studies.length}
                  description="Imported imaging studies"
                  icon={Database}
                  accent="blue"
                />

                <StatCard
                  title="Pending analysis"
                  value={pendingCount}
                  description="Studies awaiting processing"
                  icon={Clock3}
                  accent="orange"
                />

                <StatCard
                  title="Completed"
                  value={processedCount}
                  description="Studies marked completed"
                  icon={Activity}
                  accent="green"
                />

                <StatCard
                  title="CT studies"
                  value={
                    studies.filter(
                      (study) =>
                        study.modality.toUpperCase() === "CT"
                    ).length
                  }
                  description="Computed tomography studies"
                  icon={FileImage}
                  accent="purple"
                />
              </div>

              {/* Recent studies */}
              <section className="panel studies-panel">
                <div className="panel-heading">
                  <div>
                    <h2>Recent studies</h2>
                    <p>
                      Select a study to explore its details.
                    </p>
                  </div>

                  <button
                    className="text-button"
                    onClick={() => {
                      setSelectedStudy(null);
                      setActivePage("Studies");
                    }}
                  >
                    View all <ArrowUpRight size={16} />
                  </button>
                </div>

                <div className="table-toolbar">
                  <div className="search-box">
                    <Search size={17} />

                    <input
                      value={search}
                      onChange={(event) =>
                        setSearch(event.target.value)
                      }
                      placeholder="Search by study ID or modality..."
                    />
                  </div>

                  <span className="result-count">
                    {filteredStudies.length} studies
                  </span>
                </div>

                {renderStudiesTable(5)}
              </section>

              {/* Research notice */}
              <div className="notice-panel">
                <div className="notice-icon">
                  <Activity size={19} />
                </div>

                <div>
                  <strong>Research prototype notice</strong>
                  <p>
                    AI-generated segmentation is experimental and
                    must not be used for clinical diagnosis or treatment.
                  </p>
                </div>
              </div>
            </>
          )}
        </section>
      </main>

      {/* Orthanc study import modal */}
      {showImport && (
        <div className="modal-backdrop">
          <div className="modal">
            <div className="modal-heading">
              <div>
                <h2>Import CT study</h2>
                <p>
                  Import an existing study from Orthanc.
                </p>
              </div>

              <button
                className="icon-button"
                onClick={() => setShowImport(false)}
              >
                <X size={19} />
              </button>
            </div>

            <form onSubmit={handleImport}>
              <label htmlFor="orthanc-id">
                Orthanc Study ID
              </label>

              <input
                id="orthanc-id"
                value={orthancId}
                onChange={(event) =>
                  setOrthancId(event.target.value)
                }
                placeholder="Enter Orthanc Study ID"
                required
              />

              <div className="modal-actions">
                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => setShowImport(false)}
                >
                  Cancel
                </button>

                <button
                  type="submit"
                  className="primary-button"
                  disabled={importing}
                >
                  <ArrowDownToLine size={17} />
                  {importing ? "Importing..." : "Import study"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
