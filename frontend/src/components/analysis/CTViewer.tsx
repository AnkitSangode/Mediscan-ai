
import { useEffect, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Layers,
  RefreshCw,
} from "lucide-react";
import {
  predictionService,
  type PredictionMetadata,
} from "../../services/api";
import "./CTViewer.css";

interface CTViewerProps {
  predictionId: string;
}

export default function CTViewer({ predictionId }: CTViewerProps) {
  const [metadata, setMetadata] = useState<PredictionMetadata | null>(null);
  const [sliceIndex, setSliceIndex] = useState(0);
  const [overlay, setOverlay] = useState(true);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [loadingMetadata, setLoadingMetadata] = useState(true);
  const [loadingImage, setLoadingImage] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Load scan metadata whenever the prediction changes.
  useEffect(() => {
    let cancelled = false;

    async function loadMetadata() {
      setLoadingMetadata(true);
      setError(null);
      setMetadata(null);
      setSliceIndex(0);

      try {
        const result = await predictionService.getMetadata(predictionId);

        if (!cancelled) {
          setMetadata(result);
        }
      } catch {
        if (!cancelled) {
          setError("Unable to load CT scan metadata.");
        }
      } finally {
        if (!cancelled) {
          setLoadingMetadata(false);
        }
      }
    }

    void loadMetadata();

    return () => {
      cancelled = true;
    };
  }, [predictionId]);

  // Fetch the selected CT slice and its optional segmentation overlay.
  useEffect(() => {
    if (!metadata) return;

    let cancelled = false;
    let objectUrl: string | null = null;

    async function loadSlice() {
      setLoadingImage(true);
      setError(null);

      try {
        const blob = await predictionService.getSlice(
          predictionId,
          sliceIndex,
          overlay
        );

        if (cancelled) return;

        objectUrl = URL.createObjectURL(blob);
        setImageUrl(objectUrl);
      } catch {
        if (!cancelled) {
          setImageUrl(null);
          setError("Unable to load this CT slice. Please try again.");
        }
      } finally {
        if (!cancelled) {
          setLoadingImage(false);
        }
      }
    }

    void loadSlice();

    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [predictionId, metadata, sliceIndex, overlay]);

  const totalSlices = metadata?.num_slices ?? 0;

  const goToPreviousSlice = () => {
    setSliceIndex((current) => Math.max(0, current - 1));
  };

  const goToNextSlice = () => {
    setSliceIndex((current) =>
      Math.min(totalSlices - 1, current + 1)
    );
  };

  if (loadingMetadata) {
    return (
      <div className="ct-viewer-state">
        <RefreshCw className="ct-viewer-spinner" size={22} />
        <p>Loading CT scan information...</p>
      </div>
    );
  }

  if (!metadata) {
    return (
      <div className="ct-viewer-error">
        {error || "CT scan information is unavailable."}
      </div>
    );
  }

  return (
    <section className="ct-viewer">
      <div className="ct-viewer-header">
        <div>
          <h2>CT Scan Viewer</h2>
          <p>Axial slice visualization</p>
        </div>

        <button
          type="button"
          className={`ct-overlay-button ${overlay ? "active" : ""}`}
          onClick={() => setOverlay((current) => !current)}
          aria-pressed={overlay}
        >
          <Layers size={16} />
          {overlay ? "Overlay On" : "Overlay Off"}
        </button>
      </div>

      <div className="ct-viewer-image-container">
        {loadingImage && (
          <div className="ct-image-loading">
            <RefreshCw className="ct-viewer-spinner" size={24} />
            <span>Loading slice...</span>
          </div>
        )}

        {imageUrl && (
          <img
            src={imageUrl}
            alt={`CT scan slice ${sliceIndex + 1}`}
            className="ct-viewer-image"
          />
        )}

        {!loadingImage && error && (
          <div className="ct-viewer-error">{error}</div>
        )}

        <div className="ct-image-label">
          <span>CT</span>
          {overlay && <span>Segmentation overlay</span>}
        </div>
      </div>

      <div className="ct-viewer-controls">
        <div className="ct-slice-navigation">
          <button
            type="button"
            onClick={goToPreviousSlice}
            disabled={sliceIndex === 0 || loadingImage}
            aria-label="Previous slice"
          >
            <ChevronLeft size={20} />
          </button>

          <span className="ct-slice-count">
            Slice {sliceIndex + 1} / {totalSlices}
          </span>

          <button
            type="button"
            onClick={goToNextSlice}
            disabled={sliceIndex >= totalSlices - 1 || loadingImage}
            aria-label="Next slice"
          >
            <ChevronRight size={20} />
          </button>
        </div>

        <input
          type="range"
          min={0}
          max={Math.max(0, totalSlices - 1)}
          value={sliceIndex}
          onChange={(event) => setSliceIndex(Number(event.target.value))}
          className="ct-slice-slider"
          aria-label="CT slice position"
        />

        <div className="ct-viewer-metadata">
          <span>
            Slice spacing: {metadata.slice_spacing} mm
          </span>
          <span>
            Pixel spacing: {metadata.pixel_spacing.join(" × ")} mm
          </span>
          <span>
            Dimensions: {metadata.shape.join(" × ")}
          </span>
        </div>
      </div>

      <div className="ct-viewer-disclaimer">
        Research visualization only. The segmentation overlay is experimental
        and must not be used for clinical diagnosis or treatment decisions.
      </div>
    </section>
  );
}
