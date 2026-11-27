
import {
  Activity,
  LayoutDashboard,
  ScanLine,
  Settings,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";

interface SidebarProps {
  activePage: string;
  onNavigate: (page: string) => void;
}

const navigation = [
  { name: "Dashboard", icon: LayoutDashboard },
  { name: "Studies", icon: ScanLine },
  { name: "AI Analysis", icon: Activity },
  { name: "Reviews", icon: ShieldCheck },
];

export default function Sidebar({
  activePage,
  onNavigate,
}: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-icon">
          <Stethoscope size={23} />
        </div>

        <div>
          <h2>MediScan AI</h2>
          <span>Medical Intelligence</span>
        </div>
      </div>

      <div className="nav-label">WORKSPACE</div>

      <nav className="navigation">
        {navigation.map((item) => {
          const Icon = item.icon;

          return (
            <button
              key={item.name}
              className={`nav-item ${
                activePage === item.name ? "active" : ""
              }`}
              onClick={() => onNavigate(item.name)}
            >
              <Icon size={19} />
              <span>{item.name}</span>
            </button>
          );
        })}
      </nav>

      <div className="sidebar-bottom">
        <button
          className="nav-item"
          onClick={() => onNavigate("Settings")}
        >
          <Settings size={19} />
          <span>Settings</span>
        </button>

        <div className="system-status">
          <span className="status-dot" />
          <div>
            <strong>System operational</strong>
            <small>Research environment</small>
          </div>
        </div>
      </div>
    </aside>
  );
}
