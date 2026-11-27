"use client";

import { useEffect, useState } from "react";
import type { User } from "@supabase/supabase-js";
import { createClient, isSupabaseConfigured } from "@/lib/supabase/client";
import { GarmentItem } from "@/types/fitfolio";
import { AuthView } from "./AuthView";
import { WardrobeView } from "./WardrobeView";
import { OutfitStudioView } from "./OutfitStudioView";
import { LookbookView } from "./LookbookView";

type TabId = "wardrobe" | "outfit" | "lookbook";

export function FitfolioShell() {
  const [user, setUser] = useState<User | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [activeTab, setActiveTab] = useState<TabId>("wardrobe");
  const [isDarkMode, setIsDarkMode] = useState(true); // Default: Espresso Noir (Dark)
  const [prelockItem, setPrelockItem] = useState<GarmentItem | null>(null);
  const [lookbookRefreshKey, setLookbookRefreshKey] = useState(0);

  useEffect(() => {
    document.documentElement.setAttribute(
      "data-theme",
      isDarkMode ? "dark" : "light"
    );
  }, [isDarkMode]);

  const configured = isSupabaseConfigured();

  useEffect(() => {
    if (!configured) {
      setAuthChecked(true);
      return;
    }
    const supabase = createClient();
    supabase.auth.getUser().then(({ data }) => {
      setUser(data.user ?? null);
      setAuthChecked(true);
    });

    const {
      data: { subscription },
    } = supabase.auth.onAuthStateChange((_event, session) => {
      setUser(session?.user ?? null);
    });

    return () => subscription.unsubscribe();
  }, [configured]);

  const handleSignOut = async () => {
    const supabase = createClient();
    await supabase.auth.signOut();
    setUser(null);
  };

  const handleStyleInStudio = (item: GarmentItem) => {
    setPrelockItem(item);
    setActiveTab("outfit");
  };

  if (!authChecked) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <p className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
          Loading Fitfolio...
        </p>
      </div>
    );
  }

  if (!configured) {
    return (
      <div className="min-h-screen flex items-center justify-center p-6">
        <div className="dialog-surface w-full max-w-lg p-8 space-y-5">
          <div className="space-y-1">
            <h1 className="text-2xl font-extrabold tracking-[0.15em]">FITFOLIO</h1>
            <p className="text-xs font-semibold tracking-widest uppercase" style={{ color: "var(--text-muted)" }}>
              Supabase Setup Required
            </p>
          </div>

          <p className="text-sm" style={{ color: "var(--text-secondary)" }}>
            To enable user login, wardrobe database, and image storage, connect your Supabase project:
          </p>

          <ol className="list-decimal list-inside space-y-2 text-xs" style={{ color: "var(--text-secondary)" }}>
            <li>
              Run <code className="px-1.5 py-0.5 rounded bg-black/5 font-mono">supabase/schema.sql</code> in your Supabase SQL Editor.
            </li>
            <li>
              Add <code className="px-1.5 py-0.5 rounded bg-black/5 font-mono">NEXT_PUBLIC_SUPABASE_URL</code> and{" "}
              <code className="px-1.5 py-0.5 rounded bg-black/5 font-mono">NEXT_PUBLIC_SUPABASE_ANON_KEY</code> to{" "}
              <code className="px-1.5 py-0.5 rounded bg-black/5 font-mono">frontend/.env.local</code>.
            </li>
            <li>Restart <code className="px-1.5 py-0.5 rounded bg-black/5 font-mono">npm run dev</code> and refresh this page.</li>
          </ol>
        </div>
      </div>
    );
  }

  if (!user) {
    return (
      <AuthView
        onAuthSuccess={async () => {
          const supabase = createClient();
          const { data } = await supabase.auth.getUser();
          setUser(data.user ?? null);
        }}
      />
    );
  }

  return (
    <div className="h-screen flex flex-col md:flex-row overflow-hidden">
      {/* Sidebar (Desktop) / Topbar (Mobile) */}
      <aside
        className="w-full md:w-[220px] shrink-0 flex md:flex-col justify-between gap-3 p-4 md:py-6 md:px-4 border-b md:border-b-0 md:border-r"
        style={{
          backgroundColor: "var(--bg-sidebar)",
          borderColor: "var(--border-color)",
        }}
      >
        <div className="flex md:flex-col items-center md:items-stretch gap-4 md:gap-3">
          {/* Brand */}
          <div className="md:px-2 md:pb-4">
            <h1 className="text-[19px] font-extrabold tracking-[2px]">FITFOLIO</h1>
            <p
              className="text-[9px] font-semibold tracking-[1px] uppercase"
              style={{ color: "var(--text-muted)" }}
            >
              AI DIGITAL WARDROBE
            </p>
          </div>

          {/* Nav Items */}
          <nav className="flex md:flex-col gap-1.5">
            {(
              [
                { id: "wardrobe", label: "👕  Wardrobe" },
                { id: "outfit", label: "✨  Outfit Studio" },
                { id: "lookbook", label: "📖  Lookbook" },
              ] as const
            ).map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className="text-left px-3.5 py-2.5 rounded-lg text-[13px] transition-colors cursor-pointer"
                  style={{
                    backgroundColor: active
                      ? isDarkMode
                        ? "var(--bg-card)"
                        : "var(--bg-app)"
                      : "transparent",
                    color: active ? "var(--text-primary)" : "var(--text-secondary)",
                    fontWeight: active ? 700 : 500,
                  }}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Bottom Controls */}
        <div className="flex md:flex-col items-center md:items-stretch gap-2">
          <div className="hidden md:flex items-center justify-between gap-2 px-2 py-1 text-[11px]">
            <span className="truncate" style={{ color: "var(--text-muted)" }} title={user.email ?? ""}>
              {user.email}
            </span>
            <button
              type="button"
              onClick={handleSignOut}
              className="text-[11px] font-medium hover:underline cursor-pointer shrink-0"
              style={{ color: "var(--text-secondary)" }}
            >
              Sign out
            </button>
          </div>

          <button
            type="button"
            onClick={() => setIsDarkMode((d) => !d)}
            className="btn-ghost px-3 py-2 text-xs font-medium cursor-pointer text-center"
          >
            {isDarkMode ? "☼  Limestone Atelier" : "☾  Espresso Noir"}
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 min-w-0 min-h-0 overflow-hidden">
        {activeTab === "wardrobe" && (
          <WardrobeView userId={user.id} onStyleInStudio={handleStyleInStudio} />
        )}
        {activeTab === "outfit" && (
          <OutfitStudioView
            prelockItem={prelockItem}
            onPrelockConsumed={() => setPrelockItem(null)}
            onSavedToLookbook={() => setLookbookRefreshKey((k) => k + 1)}
          />
        )}
        {activeTab === "lookbook" && (
          <LookbookView refreshKey={lookbookRefreshKey} />
        )}
      </main>
    </div>
  );
}
