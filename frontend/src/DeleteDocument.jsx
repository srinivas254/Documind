
import { useState } from "react";
import { Trash2, Loader2, AlertCircle, CheckCircle } from "lucide-react";

export function DeleteDocument() {
  const [documentId, setDocumentId] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const handleDelete = async (e) => {
    e.preventDefault();

    setError("");
    setSuccess("");

    try {
      setLoading(true);

      const response = await fetch(
        `${import.meta.env.VITE_API_URL}/documents/${documentId.trim()}`,
        {
          method: "DELETE",
        }
      );

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || "Failed to delete document.");
      }

      setSuccess("Document deleted successfully!");
      setDocumentId("");

    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="w-full min-w-0 rounded-xl border border-gray-200 p-5 sm:p-6 shadow-sm">

      <div className="flex items-center gap-3 mb-5">
        <div className="p-2 rounded-lg bg-red-100">
          <Trash2 className="w-5 h-5 text-red-600" />
        </div>

        <h2 className="text-lg font-semibold">
          Delete Document
        </h2>
      </div>

      <form onSubmit={handleDelete} className="space-y-4">

        <div>
          <label className="block text-sm font-medium mb-2">
            Document UUID
          </label>

          <input
            type="text"
            value={documentId}
            onChange={(e) => {
              setDocumentId(e.target.value);
              setError("");
              setSuccess("");
            }}
            placeholder="Enter document UUID"
            required
            className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-red-500"
          />
        </div>

        {error && (
          <div className="flex items-center gap-2 text-sm text-red-600">
            <AlertCircle className="w-4 h-4 shrink-0" />
            {error}
          </div>
        )}

        {success && (
          <div className="flex items-center gap-2 text-sm text-green-600">
            <CheckCircle className="w-4 h-4 shrink-0" />
            {success}
          </div>
        )}

        <button
          type="submit"
          disabled={!documentId.trim() || loading}
          className="w-full flex items-center justify-center gap-2 rounded-lg bg-red-600 px-4 py-2.5 text-white font-medium hover:bg-red-700 disabled:opacity-60 disabled:cursor-not-allowed cursor-pointer"
        >
          {loading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              Deleting...
            </>
          ) : (
            <>
              <Trash2 className="w-4 h-4" />
              Delete Document
            </>
          )}
        </button>

      </form>
    </div>
  );
}
