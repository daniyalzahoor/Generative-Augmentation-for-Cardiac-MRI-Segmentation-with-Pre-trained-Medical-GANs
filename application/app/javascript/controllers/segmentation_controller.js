import { Controller } from "@hotwired/stimulus"

// Handles the segmentation button click:
//  - Shows a loading state
//  - Polls the /api/scans/:id/status endpoint
//  - Reloads the page when complete
export default class extends Controller {
  static targets = ["button", "progress"]
  static values  = { scanId: Number }

  connect() {
    // If the page loads while already processing, start polling
    if (document.querySelector('[data-segmentation-target="progress"]')) {
      this.poll()
    }
  }

  submit(event) {
    if (this.hasButtonTarget) {
      this.buttonTarget.disabled = true
      this.buttonTarget.textContent = "Processing..."
      this.buttonTarget.classList.add("opacity-50", "cursor-not-allowed")
    }
    // The form submission happens naturally; polling starts on next page load
  }

  poll() {
    if (!this.scanIdValue) return
    this._pollTimer = setInterval(async () => {
      try {
        const resp = await fetch(`/api/scans/${this.scanIdValue}/status`)
        const data = await resp.json()
        if (data.status === "completed" || data.status === "failed") {
          clearInterval(this._pollTimer)
          window.location.reload()
        }
      } catch (e) {
        // Network error — keep polling
      }
    }, 3000)
  }

  disconnect() {
    if (this._pollTimer) clearInterval(this._pollTimer)
  }
}
