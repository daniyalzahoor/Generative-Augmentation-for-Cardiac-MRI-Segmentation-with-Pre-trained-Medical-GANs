Rails.application.routes.draw do
  root "dashboard#index"

  # Scans defined first so /scans/new is matched before /scans/:id
  resources :scans do
    member do
      post :segment
    end
  end

  # Patients full CRUD; nested scans only for index/new/create with patient context
  resources :patients do
    resources :scans, only: [:index, :new, :create]
  end

  resources :results, only: [:index, :show]

  get "/model_performance", to: "model_performance#index"
  get "/about",             to: "pages#about"

  namespace :api do
    resources :scans, only: [] do
      member do
        get :status
      end
    end
  end

  get "/up", to: proc { [200, {}, ["OK"]] }
end
