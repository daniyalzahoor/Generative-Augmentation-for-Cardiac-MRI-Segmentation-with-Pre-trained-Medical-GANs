class CreatePatients < ActiveRecord::Migration[7.2]
  def change
    create_table :patients do |t|
      t.string  :name,       null: false
      t.string  :patient_id, null: false
      t.integer :age
      t.string  :gender
      t.text    :notes

      t.timestamps
    end

    add_index :patients, :patient_id, unique: true
  end
end