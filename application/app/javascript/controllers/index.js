// Import and register all your controllers from the importmap via controllers/**/*_controller
import { application } from "controllers/application"

// Eagerly load controllers defined in the import map under controllers/**/*_controller
import { eagerLoadControllersFrom } from "@hotwired/stimulus-loading"
eagerLoadControllersFrom("controllers", application)
