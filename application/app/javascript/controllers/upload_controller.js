import { Controller } from "@hotwired/stimulus"

// Shows an image preview when a file is selected in the scan upload form
export default class extends Controller {
  static targets = ["input", "dropzone"]

  connect() {
    // Drag-and-drop support
    const dz = this.dropzoneTarget
    if (dz) {
      dz.addEventListener("dragover",  e => { e.preventDefault(); dz.classList.add("border-cardiac-400") })
      dz.addEventListener("dragleave", ()  => dz.classList.remove("border-cardiac-400"))
      dz.addEventListener("drop", e => {
        e.preventDefault()
        dz.classList.remove("border-cardiac-400")
        if (e.dataTransfer.files.length) {
          this.inputTarget.files = e.dataTransfer.files
          this.showPreview(e.dataTransfer.files[0])
        }
      })
    }
  }

  preview(event) {
    const file = event.target.files[0]
    if (file) this.showPreview(file)
  }

  showPreview(file) {
    const previewContainer = document.getElementById("preview-container")
    const previewImg       = document.getElementById("preview-img")
    const previewName      = document.getElementById("preview-name")
    const uploadPrompt     = document.getElementById("upload-prompt")

    if (!previewContainer) return

    const isImage = file.type.startsWith("image/")
    if (isImage) {
      const reader = new FileReader()
      reader.onload = e => {
        previewImg.src = e.target.result
        previewContainer.classList.remove("hidden")
        if (uploadPrompt) uploadPrompt.classList.add("hidden")
      }
      reader.readAsDataURL(file)
    } else {
      // NIfTI or other non-image
      previewImg.src = ""
      previewContainer.classList.remove("hidden")
      if (uploadPrompt) uploadPrompt.classList.add("hidden")
    }
    if (previewName) previewName.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`
  }
}
